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

// /// Represents a single song, with it's 16 channels in parallel.
// #[derive(Default, Clone, derive_new::new)]
// pub struct SingleSong {
//     /// Each channel is divided in sequential quantized ticks.
//     ///
//     /// All channels have the same length of notes.
//     pub channels: [Vec<SingleTickNotes>; 16],
// }

/// Emits [`SingleSong`]s.
///
/// When `sort_channels` is set, MIDI channel positions are placed in a fixed
/// **canonical** order (no shuffling): the 15 non-drum lanes are sorted by their
/// instrument program value, and the single drum lane is pinned to channel 9.
pub async fn midi_reader_worker(
    note_sequence_config: NoteSequenceConfig,
    io_config: OuterConfig,
    mut rng: ChaCha8Rng,
    shuffle_songs: bool,
    sort_channels: bool,
    songs_tx: async_channel::Sender<ChannelsNotes>,
) -> Result<(), Error> {
    let mut songs = vec![];
    for entry in glob::glob(crate::MIDI_FILES_PATTERN)? {
        let path = entry?;
        let filename = path.file_name().unwrap().to_string_lossy();
        let bytes = tokio::fs::read(&path).await?;
        let smf = Smf::parse(&bytes)?;
        songs.push((filename.to_string(), smf.make_static()));
    }

    'outer: loop {
        // shuffle songs' order
        if shuffle_songs {
            songs.shuffle(&mut rng);
        }
        for song in songs.iter() {
            log::info!("sending song {}", song.0);
            let mut channels_notes = smf_to_channels_notes(
                song.1.clone(),
                &note_sequence_config,
                &io_config,
                sort_channels,
            );
            // Stamp the canonical per-song id so the AE trainer can key per-lane
            // loss scores by `(song, original_channel)`.
            channels_notes.song_id =
                crate::auto_encoder::lane_score::LaneId::song_hash(&song.0);
            if let Err(_err) = songs_tx.send(channels_notes).await {
                break 'outer;
            }
        }
    }
    Ok(())
}

/// Parse one (already-loaded) SMF into the 16-lane [`ChannelsNotes`] the trainer
/// consumes. Shared by [`midi_reader_worker`] and the optional fixed sample-song
/// loader (`TrainingConfig::sample_song_path`) so both honour the same
/// channel-ordering convention.
///
/// When `sort_channels` is set the channel positions are placed in a fixed
/// **canonical** order (no shuffling): the 15 non-drum lanes are sorted by their
/// instrument program value, and the single drum lane is pinned to channel 9.
pub fn smf_to_channels_notes(
    smf: Smf<'static>,
    note_sequence_config: &NoteSequenceConfig,
    io_config: &OuterConfig,
    sort_channels: bool,
) -> ChannelsNotes {
    let note_sequence =
        crate::auto_encoder::note_sequence::notes_sequence(smf, note_sequence_config, io_config);

    let mut note_sequence_: Vec<(usize, NoteSequence)> =
        note_sequence.channels.into_iter().enumerate().collect();
    if sort_channels {
        // Canonical, song-independent channel ordering. We sort the non-drum lanes
        // by their instrument *program value* — an intrinsic property of the
        // instrument, so the resulting lane position reveals nothing about the
        // song's dynamics (note density, onset timing, etc.). The single drum lane
        // stays pinned to channel 9 (the MIDI drum convention the note-sequence
        // builder already enforces). Silent (no-instrument) lanes sort last via a
        // sentinel key; ties break by original channel index for determinism. No RNG
        // is used here.
        //
        // A lane's instrument is its first tick that selects one
        // (`InstrumentIndex.0` is monotonic in program value, with drums at the high
        // end — see `instruments.rs`).
        let lane_key = |ch: &NoteSequence| -> usize {
            ch.notes
                .iter()
                .find_map(|t| t.get_instrument())
                .map(|i| i.0)
                .unwrap_or(usize::MAX)
        };
        // Channel 9 is the canonical drum lane; lift it out, sort the remaining 15
        // by (instrument program, original index), then re-insert the drum lane at
        // position 9.
        let drum = note_sequence_.remove(9);
        note_sequence_.sort_by_key(|(orig, ch)| (lane_key(ch), *orig));
        note_sequence_.insert(9, drum);
    }

    let mut channels = core::array::from_fn(|_| NoteSequence::default());
    for i in 0..16 {
        let notes = core::mem::take(&mut note_sequence_[i].1);
        channels[i] = notes;
    }
    // `song_id` defaults to 0 here; the training reader stamps the real per-song
    // hash after this call (the only path that scores lanes).
    ChannelsNotes {
        channels,
        song_id: 0,
    }
}

// TODO: when the batch_size is implemented, the layer0 won't have only a size of 16
/// batch_size * 16 lanes > sub-lane > chunks of exact patch_dim.

/// Represents a [`SingleSong`], with it's 16 channels in parallel.
/// The notes are chunked as patches.
#[derive(Default, Clone, derive_new::new)]
pub struct MiniEpoch {
    /// Each channel is divided in sequential patches (or batches).
    ///
    /// All channels have the same length of note patches.
    pub channels: [Vec<NotesPatch>; 16],

    /// Canonical per-song id, copied from the source [`ChannelsNotes::song_id`] so the
    /// trainer can build a [`crate::auto_encoder::lane_score::LaneId`] when pushing a
    /// lane into the pool. `0` for the content-only constructors that never score lanes.
    pub song_id: u64,
}

impl MiniEpoch {
    /// Replicates a single notes_patch to all 16 MIDI channels,
    /// each as a single starting chunk.
    pub fn from_single_notes_patch(notes_patch: NotesPatch) -> Self {
        Self {
            channels: core::array::from_fn(|_i| vec![notes_patch.clone()]),
            song_id: 0,
        }
    }

    pub fn from_single_song(song: &ChannelsNotes, io_config: &OuterConfig) -> Self {
        let lanes = song;

        // split each lane into chunks of exactly `patch_dim` ticks.
        let mut level0_lanes: MiniEpoch =
            MiniEpoch::new(core::array::from_fn(|_i| Vec::new()), song.song_id);

        for i in 0..16 {
            assert!(lanes.channels.len() > i);
            assert!(lanes.channels[i].notes.len() > 0);

            // Build the lane's full tick stream with two lead-in ticks prepended
            // (rather than two whole lead-in patches), so within the first window:
            //   - tick 0: a null tick (no notes, no instrument) — a common/null/
            //     standard starting point during generation.
            //   - tick 1: an instrument-only tick (the first tick's instrument with
            //     its notes cleared) — lets the instrument be set/configured up
            //     front during generation.
            //   - tick 2..: the actual song ticks.
            // TODO: add another null/instrument lead-in in-between separate songs.
            let null_tick = SingleTickNotes::new(&io_config);
            let instrument_tick = lanes.channels[i].notes[0].clone().clear_notes();

            let mut ticks = Vec::with_capacity(2 + lanes.channels[i].notes.len());
            ticks.push(null_tick);
            ticks.push(instrument_tick);
            ticks.extend(lanes.channels[i].notes.iter().cloned());

            // TODO: don't discard the trailing partial chunk (pad with zeroes).
            // note: lasting data beyond the last full chunk is discarded; this is
            // somewhat avoidable once songs are sequentialized.
            let level1_lane = &mut level0_lanes.channels[i];
            for chunk in ticks.chunks_exact(io_config.patch_dim) {
                level1_lane.push(NotesPatch::new(chunk.to_vec()));
            }
        }

        level0_lanes
    }

    /// Like [`Self::from_single_song`], but rewrites each lane through the **stack
    /// expansion** ([`crate::auto_encoder::note_sequence::expand_lane`]) — the always-on
    /// V2 representation the AE per-lane training consumes (the hunter / lane loop). The
    /// expansion serializes each simultaneous multi-finger change into atomic
    /// single-change ticks (carrying the stack bit + Phase-B held keys) and folds the
    /// song-start instrument establishment into the lane's first tick, so no separate
    /// null/instrument lead-in is prepended. Lanes are independent / **ragged** (different
    /// expanded lengths) — fine for the per-lane AE, which reads one channel at a time.
    /// (The AR's 16-lane joint path keeps [`Self::from_single_song`] until its global
    /// alignment lands.)
    pub fn from_single_song_stacked(song: &ChannelsNotes, io_config: &OuterConfig) -> Self {
        let mut level0_lanes: MiniEpoch =
            MiniEpoch::new(core::array::from_fn(|_i| Vec::new()), song.song_id);
        for i in 0..16 {
            assert!(song.channels.len() > i);
            let ticks = crate::auto_encoder::note_sequence::expand_lane(
                &song.channels[i].notes,
                io_config,
            );
            let level1_lane = &mut level0_lanes.channels[i];
            for chunk in ticks.chunks_exact(io_config.patch_dim) {
                level1_lane.push(NotesPatch::new(chunk.to_vec()));
            }
        }
        level0_lanes
    }

    // TODO: consider doing the tensor preparation in another device
    // https://burn.dev/books/burn/performance/good-practices/asynchronous-execution.html#using-different-backends-for-different-tasks
    // TODO: this will be different when patches are read sequentially
    //
    /// All 16 MIDI channels for a single patch.
    ///
    /// # Shapes
    ///   - Output channels_ipatch `[16, `[`OuterConfig::patch_dim`],  [`OuterConfig::io_dim`] ].
    pub fn single_patch_to_tensor(
        &self,
        ith_patch: usize,
        outer_io: &OuterConfig,
        device: &Device,
    ) -> Tensor<3> {
        let channels_ipatch: Vec<Tensor<2>> = self
            .channels
            .iter()
            .map(|patches: &Vec<NotesPatch>| {
                let ipatch = &patches[ith_patch];
                let single_channel_ipatch: Tensor<2> = ipatch.to_tensor(outer_io, device);
                single_channel_ipatch
            })
            .collect();
        let channels_ipatch: Tensor<3> = Tensor::stack(channels_ipatch, 0);
        assert_eq!(
            [16, outer_io.patch_dim, outer_io.io_dim()],
            channels_ipatch.dims()
        );
        channels_ipatch
    }

    /// All 16 MIDI channels for a contiguous **range** of patches
    /// `[start_patch, start_patch + count)`, flattened along time into one
    /// sequence tensor — the patches' ticks are concatenated end-to-end.
    ///
    /// This is the batched counterpart of [`Self::single_patch_to_tensor`]: it
    /// lets the whole AR inner-patch be built (and then encoded with a single
    /// parallel SSM scan) in one call instead of `count` per-patch round-trips.
    ///
    /// # Shapes
    ///   - Output `[16, count * `[`OuterConfig::patch_dim`]`, `[`OuterConfig::io_dim`]`]`
    ///     (with the per-tick codec `patch_dim == 1`, this is `[16, count, io_dim]`).
    pub fn patch_range_to_tensor(
        &self,
        start_patch: usize,
        count: usize,
        outer_io: &OuterConfig,
        device: &Device,
    ) -> Tensor<3> {
        let channels_seq: Vec<Tensor<2>> = self
            .channels
            .iter()
            .map(|patches: &Vec<NotesPatch>| {
                // concat each patch's `[patch_dim, io_dim]` ticks along time →
                // `[count * patch_dim, io_dim]` for this channel.
                let ticks: Vec<Tensor<1>> = patches[start_patch..start_patch + count]
                    .iter()
                    .flat_map(|patch| patch.patch.iter())
                    .map(|tick| tick.to_tensor(device, outer_io))
                    .collect();
                Tensor::stack(ticks, 0)
            })
            .collect();
        let channels_seq: Tensor<3> = Tensor::stack(channels_seq, 0);
        assert_eq!(
            [16, count * outer_io.patch_dim, outer_io.io_dim()],
            channels_seq.dims()
        );
        channels_seq
    }

    /// Per-(channel, target-tick) AR loss weights over the patch range
    /// `[start_patch, start_patch + count)`, flattened in time. The AR predicts the
    /// *next* tick, so the targets are flat ticks `1..T` (`T = count * patch_dim`) and
    /// the result is `[16, T-1]`. Two multiplicative factors per channel-tick:
    ///   - `active_channel_weight` on ticks that carry a sounding note
    ///     ([`SingleTickNotes::has_any_note`]); silent ticks keep weight `1.0` (they
    ///     are **not** masked — the AR must still learn to predict silence, just not be
    ///     drowned by it). Mirrors the spirit of the AE's gate `note_gate_pos_weight`.
    ///   - `transition_weight` on ticks whose content changed vs the previous tick
    ///     ([`SingleTickNotes::same_content`] is false: onset / release / instrument
    ///     change); holds keep weight `1.0`.
    ///
    /// With both weights `1.0` the result is all-ones (a no-op); the caller skips this
    /// build entirely in that case.
    pub fn patch_range_ar_weights(
        &self,
        start_patch: usize,
        count: usize,
        active_channel_weight: f32,
        transition_weight: f32,
        device: &Device,
    ) -> Tensor<2> {
        let mut rows: Vec<f32> = Vec::new();
        let mut t_targets = 0;
        for patches in self.channels.iter() {
            let ticks: Vec<&SingleTickNotes> = patches[start_patch..start_patch + count]
                .iter()
                .flat_map(|p| p.patch.iter())
                .collect();
            t_targets = ticks.len() - 1;
            for i in 1..ticks.len() {
                let active = if ticks[i].has_any_note() {
                    active_channel_weight
                } else {
                    1.0
                };
                let transition = if ticks[i].same_content(ticks[i - 1]) {
                    1.0
                } else {
                    transition_weight
                };
                rows.push(active * transition);
            }
        }
        let data = burn::tensor::TensorData::new(rows, [16, t_targets]);
        Tensor::from_data(data, device)
    }

    /// Per-channel 0/1 mask of **active-or-transition** target channel-ticks: `1.0`
    /// when a note is sounding (`has_any_note`) OR the content changed vs the previous
    /// tick (`!same_content`), else `0.0`. Laid out exactly like
    /// [`Self::patch_range_ar_weights`] (target ticks `1..T`). Used to log an accuracy
    /// restricted to the musically-interesting channel-ticks, since the aggregate
    /// accuracy is dominated by abundant silent holds and tells little about whether
    /// the AR actually learned the note dynamics.
    ///
    /// # Shapes
    ///   - Output `[16, T-1]` (`T = count * patch_dim`)
    pub fn patch_range_ar_active_mask(
        &self,
        start_patch: usize,
        count: usize,
        device: &Device,
    ) -> Tensor<2> {
        let mut rows: Vec<f32> = Vec::new();
        let mut t_targets = 0;
        for patches in self.channels.iter() {
            let ticks: Vec<&SingleTickNotes> = patches[start_patch..start_patch + count]
                .iter()
                .flat_map(|p| p.patch.iter())
                .collect();
            t_targets = ticks.len() - 1;
            for i in 1..ticks.len() {
                let active = ticks[i].has_any_note();
                let transition = !ticks[i].same_content(ticks[i - 1]);
                rows.push(if active || transition { 1.0 } else { 0.0 });
            }
        }
        let data = burn::tensor::TensorData::new(rows, [16, t_targets]);
        Tensor::from_data(data, device)
    }

    /// A single MIDI channel's `ith_patch`, as a `[patch_dim, io_dim]` tensor.
    ///
    /// Used by the lane-by-lane training path (one channel at a time), where the
    /// batch dimension is the number of songs rather than the 16 channels.
    pub fn single_lane_patch_to_tensor(
        &self,
        lane: usize,
        ith_patch: usize,
        outer_io: &OuterConfig,
        device: &Device,
    ) -> Tensor<2> {
        self.channels[lane][ith_patch].to_tensor(outer_io, device)
    }

    /// Whether channel `lane` is silent for the *entire* song (no note-on, no
    /// note-off, no instrument in any tick). Such lanes carry no information and
    /// are skipped during training to save VRAM/compute.
    pub fn lane_is_empty(&self, lane: usize) -> bool {
        self.channels[lane]
            .iter()
            .all(|patch| patch.patch.iter().all(|tick| tick.is_empty()))
    }

    /// Whether channel `lane` sounds at least one note (on or off) anywhere in the song.
    /// STRICTER than `!lane_is_empty`: a lane that only ever carries an INSTRUMENT (a
    /// program set but no note in any tick) returns `false` here. Such instrument-only
    /// lanes carry no note information to reconstruct, so they are skipped from training
    /// and from the sweep exactly like fully-silent lanes. (`lane_is_empty ⇒
    /// !lane_has_any_note`, so this gate subsumes the empty-lane skip.)
    pub fn lane_has_any_note(&self, lane: usize) -> bool {
        self.channels[lane]
            .iter()
            .any(|patch| patch.patch.iter().any(|tick| tick.has_any_note()))
    }
}

/// Represents a fixed-length sequence of notes.
#[derive(Default, Clone, derive_new::new)]
pub struct NotesPatch {
    /// Each patch contains [`OuterConfig::patch_dim`] sequential quantized ticks.
    pub patch: Vec<SingleTickNotes>,
}

impl NotesPatch {
    pub fn from_single_tick_notes(notes: SingleTickNotes, outer_io: &OuterConfig) -> Self {
        Self {
            patch: vec![notes.clone(); outer_io.patch_dim],
        }
    }

    /// Tensor representation of a fixed chunk (patch), for a single MIDI channel.
    ///
    /// # Shapes
    ///   - Output single_channel_ipatch `[`[`OuterConfig::patch_dim`],  [`OuterConfig::io_dim`] ].
    pub fn to_tensor(&self, outer_io: &OuterConfig, device: &Device) -> Tensor<2> {
        let ipatch_ticks: Vec<Tensor<1>> = self
            .patch
            .iter()
            .map(|tick| tick.to_tensor(&device, &outer_io))
            .collect();
        let single_channel_ipatch: Tensor<2> = Tensor::stack(ipatch_ticks, 0);
        single_channel_ipatch
    }
}

/// Reads [`ChannelsNotes`]s, emits [`MiniEpoch`]s.
pub async fn mini_epoch_builder_worker(
    io_config: OuterConfig,
    songs_rx: async_channel::Receiver<ChannelsNotes>,
    mini_epoch_tx: async_channel::Sender<MiniEpoch>,
) -> Result<(), Error> {
    while let Ok(song) = songs_rx.recv().await {
        let mini_epoch = MiniEpoch::from_single_song(&song, &io_config);
        // TODO: don't send the whole lanes per await point, just a single exact chunk
        if let Err(_err) = mini_epoch_tx.send(mini_epoch).await {
            break;
        }
    }
    Ok(())
}

/// Pick a random instrument *different* from `current`, in the **same family**
/// (drum→drum, non-drum→non-drum). A `None` current is treated as non-drum.
///
/// Instrument indices (see `instruments.rs`): non-drum `InstrumentIndex(0..=113)`
/// (114 of them), drum `InstrumentIndex(114..=120)` (7). Used by the (c)
/// instrument change-phase to synthesize an instrument switch the model must
/// realize through `z` rather than the carried state.
fn pick_changed_instrument(
    current: Option<InstrumentIndex>,
    rng: &mut ChaCha8Rng,
) -> InstrumentIndex {
    let is_drum = current.map(|c| c.is_drum()).unwrap_or(false);
    let n_non_drum = NON_DRUM_PROGRAMS.len(); // 114
    let n_drum = DRUM_PROGRAMS.len(); // 7
    loop {
        let cand = if is_drum {
            InstrumentIndex(n_non_drum + rng.random_range(0..n_drum))
        } else {
            InstrumentIndex(rng.random_range(0..n_non_drum))
        };
        if Some(cand) != current {
            return cand;
        }
    }
}

/// Whether a lane has at least one note (on or off) within its first `ceiling`
/// patches — the window the main phase will actually read this epoch. A lane that
/// is pure note-silence across that window only feeds the main phase rests (which
/// the wide-silence phase already trains), wasting iterations that never reach
/// an active note, so it's discarded in favour of another lane. `ceiling` is
/// clamped to the lane's length by `take`.
pub(crate) fn lane_has_note_within(lane: &[NotesPatch], ceiling: usize) -> bool {
    lane.iter()
        .take(ceiling)
        .any(|patch| patch.patch.iter().any(|tick| tick.has_any_note()))
}

/// Selects the per-iteration instrument micro-batch for the all-instruments phases
/// (b set-phase, d1 wide-silence) when `max_batch` caps below the full instrument
/// count.
///
/// `instr_input` is the full `[instrument_bins, io_dim]` block (row `i` = the null
/// notes paired with instrument `i`'s one-hot, row 0 = no-instrument). Row 0 is
/// ALWAYS included; the remaining `cap - 1` rows are drawn circularly from `shuffled`
/// (a per-epoch permutation of instruments `1..instrument_bins`), advancing `cursor`.
/// A circular draw of `cap - 1 <= shuffled.len()` consecutive positions yields
/// distinct instruments, so the returned batch is unique. `max_batch == None` (or any
/// `Some(x) >= instrument_bins`) returns `instr_input` unchanged (no cap, no draw, and
/// `cursor` untouched). `Some(0)` clamps to 1 (kept consistent with "cap to `x`" rather
/// than special-cased).
fn select_instr_batch(
    instr_input: &Tensor<2>,
    shuffled: &[usize],
    cursor: &mut usize,
    max_batch: Option<usize>,
) -> Tensor<2> {
    let n_instr = instr_input.dims()[0];
    let cap = match max_batch {
        None => n_instr,
        Some(x) => x.min(n_instr).max(1),
    };
    if cap >= n_instr {
        return instr_input.clone();
    }
    // row 0 (no-instrument) always present; the rest drawn circularly from the
    // per-epoch shuffle (unique, since `cap - 1 <= shuffled.len()`).
    let mut rows: Vec<Tensor<2>> = Vec::with_capacity(cap);
    rows.push(instr_input.clone().narrow(0, 0, 1));
    for _ in 0..(cap - 1) {
        let idx = shuffled[*cursor % shuffled.len()];
        *cursor += 1;
        rows.push(instr_input.clone().narrow(0, idx, 1));
    }
    Tensor::cat(rows, 0) // [cap, io_dim]
}

/// Linear LR warmup: ramps `base_lr` up to `base_lr` over the first `warmup_steps`
/// of a phase's *own* (persistent) optimizer-step counter, then holds at `base_lr`.
/// `warmup_steps == 0` means no warmup (full rate from the first step). Keeps the
/// synthetic instrument phases from taking a divergent first step out of a cold or
/// just-un-bypassed encoder/decoder.
fn warmup_lr(base_lr: f64, step: usize, warmup_steps: usize) -> f64 {
    if warmup_steps == 0 {
        return base_lr;
    }
    base_lr * ((step + 1) as f64 / warmup_steps as f64).min(1.0)
}

/// Run one forward-only lane sweep against the current (valid) model and log its
/// `lane_sweep_*` ceiling/score percentiles to TensorBoard. Shared by the startup sweep
/// and the optional per-checkpoint sweep so both behave identically. Merges into `scores`
/// and `catalog` but does NOT persist them — the caller decides when/whether to save.
/// `log_step` is the TensorBoard x-axis (optimizer steps, matching every other chart);
/// `lanes_trained` is the recency clock (`epoch × batch_size`) stamped into
/// newly-swept lanes' `last_seen_step`.
#[allow(clippy::too_many_arguments)]
fn run_lane_sweep(
    model_v: &SoftVqVaeModel,
    model_config: &SoftVqVaeConfig,
    config: &TrainingConfig,
    valid_device: &Device,
    scores: &Mutex<LaneScores>,
    catalog: &mut LaneCatalog,
    log_acc_writer: &mut SummaryWriter,
    log_step: usize,
    lanes_trained: usize,
) {
    let scope = config
        .lane_sweep_limit
        .map(|n| format!("{n} songs"))
        .unwrap_or_else(|| "the whole corpus".into());
    log::info!(
        "lane sweep: scoring {scope} (forward-only, batch {}, seed {})",
        config.lane_sweep_batch_size,
        config.lane_sweep_seed,
    );
    let n_lanes = crate::auto_encoder::lane_hunter::sweep_lanes(
        model_v,
        model_config,
        &config.note_sequence_config,
        &config.outer_io,
        valid_device,
        crate::MIDI_FILES_PATTERN,
        config.max_consecutive_patches,
        config.lane_sweep_batch_size,
        config.lane_sweep_limit,
        config.lane_sweep_seed,
        scores,
        catalog,
        lanes_trained,
    )
    .expect("lane sweep failed");

    let qs = [0.50, 0.90, 0.95, 0.99, 1.0];
    let labels = ["p50", "p90", "p95", "p99", "max"];
    // Snapshot the percentiles/means under a single brief lock (the heavy sweep already ran
    // lock-free above).
    let (loss_pcts, score_pcts, mean_loss, mean_score) = {
        let scores = scores.lock().expect("lane scores mutex poisoned");
        (
            scores.mean_loss_percentiles(&qs),
            scores.score_percentiles(&qs),
            scores.mean_loss(),
            scores.mean_score(),
        )
    };
    let mut ceil_w: HashMap<String, f32> = HashMap::new();
    for (l, v) in labels.iter().zip(loss_pcts.iter()) {
        ceil_w.insert((*l).to_string(), *v);
    }
    ceil_w.insert("mean".into(), mean_loss);
    ceil_w.insert("lanes".into(), n_lanes as f32);
    log_acc_writer.add_scalars("lane_sweep_ceiling", &ceil_w, log_step);
    let mut score_w: HashMap<String, f32> = HashMap::new();
    for (l, v) in labels.iter().zip(score_pcts.iter()) {
        score_w.insert((*l).to_string(), *v);
    }
    score_w.insert("mean".into(), mean_score);
    log_acc_writer.add_scalars("lane_sweep_score", &score_w, log_step);
    log_acc_writer.flush();
    log::info!(
        "lane sweep done: {n_lanes} lanes scored; ceiling(mean-loss) p50/p95/p99/max = {:0>6.3}/{:0>6.3}/{:0>6.3}/{:0>6.3}, mean {:0>6.3}",
        loss_pcts[0],
        loss_pcts[2],
        loss_pcts[3],
        loss_pcts[4],
        mean_loss,
    );
}

/// Log the corpus-wide **training frontier**: the average, over every catalogued lane, of
/// how far training has reached into the lane (`reached / max_iters`, where `max_iters =
/// min(len, max_consecutive_patches)`; never-trained lanes count as 0). `100%` ⇒ every lane
/// is trained to its last reachable patch. Called whenever the catalogs are (re)built —
/// startup and each checkpoint. Needs the FULL catalog (built up front) to be meaningful, so
/// the denominator is the whole corpus rather than only the lanes seen so far.
fn log_frontier(
    catalog: &LaneCatalog,
    scores: &LaneScores,
    max_consecutive_patches: usize,
    writer: &mut SummaryWriter,
    step: usize,
) {
    let (sum, n) = catalog.frontier_sum(scores, max_consecutive_patches);
    if n == 0 {
        return;
    }
    let avg_pct = 100.0 * sum / n as f32;
    let mut w: HashMap<String, f32> = HashMap::new();
    w.insert("avg_pct".into(), avg_pct);
    writer.add_scalars("frontier", &w, step);
    writer.flush();
    log::info!("frontier: avg {avg_pct:0>5.1}% trained-depth over {n} catalogued lanes");
}

/// Per-phase skip scheduler for the synthetic instrument phases (see
/// [`TrainingConfig::phase_skip_max_epochs`]). While a phase sits at its accuracy
/// target, a cheap forward-only probe confirms health and the phase is then skipped
/// for a doubling run of epochs (`1, 2, 4, …` up to `max_skip`) before the next
/// probe; a probe below target resets it to running (probing) every epoch.
/// `max_skip == 0` disables skipping (the phase always probes/runs).
struct PhaseGate {
    /// Epochs still to skip — with no probe and no work — before the next probe.
    skip_remaining: usize,
    /// Length of the current skip window; doubles per consecutive healthy probe.
    window: usize,
    max_skip: usize,
}

impl PhaseGate {
    fn new(max_skip: usize) -> Self {
        Self {
            skip_remaining: 0,
            window: 0,
            max_skip,
        }
    }

    /// At the top of a phase: consume one blind-skip if the window allows it.
    /// Returns `true` when the phase should be skipped this epoch without probing.
    fn take_skip(&mut self) -> bool {
        if self.skip_remaining > 0 {
            self.skip_remaining -= 1;
            true
        } else {
            false
        }
    }

    /// Record a probe outcome and schedule the next skip window.
    fn record(&mut self, healthy: bool) {
        if !healthy || self.max_skip == 0 {
            self.window = 0;
            self.skip_remaining = 0;
            return;
        }
        self.window = if self.window == 0 {
            1
        } else {
            (self.window * 2).min(self.max_skip)
        };
        self.skip_remaining = self.window;
    }

    /// Force the next check to probe instead of blind-skipping — used when an earlier
    /// phase in the same epoch actually ran and perturbed the model.
    fn force_probe(&mut self) {
        self.skip_remaining = 0;
    }
}

/// Immutable context the synthetic instrument phases ([`wide_phase_step`],
/// [`probe_wide_acc`], [`run_set_phase`], [`run_wide_silence_phase`]) all need. Bundles
/// the references they share — the configs, the train / `valid` devices, and the
/// precomputed step-0 / infinite-hold clocks for each — so the phase functions take a
/// single `&PhaseCtx` instead of a long capture list. Built once near the top of
/// [`train`], after the clocks are constructed, and passed down by shared reference.
struct PhaseCtx<'a> {
    config: &'a TrainingConfig,
    model_config: &'a SoftVqVaeConfig,
    /// Autodiff device (the training steps).
    train_device: &'a Device,
    /// Inner, non-autodiff device (the forward-only health probes).
    valid_device: &'a Device,
    /// Step-0 clock for the autodiff phases (`None` when the clock is disabled).
    clock_step0_train: &'a Option<Tensor<2>>,
    /// All-zeros infinite-hold clock for the autodiff phases.
    clock_zeros_train: &'a Option<Tensor<2>>,
    /// Step-0 clock for the `valid`-device probe.
    clock_step0_valid: &'a Option<Tensor<2>>,
    /// All-zeros infinite-hold clock for the `valid`-device probe.
    clock_zeros_valid: &'a Option<Tensor<2>>,
}

/// Fresh encoder SSM caches at `batch`, on `device`. Factored from the inline per-batch
/// builders so the main loop and the synthetic-phase functions share one constructor.
fn build_encoder_caches(model_config: &SoftVqVaeConfig, batch: usize, device: &Device) -> Mamba3Caches {
    cache::Mamba3SingleSsdCachesConfig::new_from_block_config(
        model_config.encoder.n_layer,
        batch,
        model_config.encoder.mamba_block.clone(),
    )
    .init(device)
    .into()
}

/// Fresh decoder SSM caches at `batch`, on `device`.
fn build_decoder_caches(model_config: &SoftVqVaeConfig, batch: usize, device: &Device) -> Mamba3Caches {
    cache::Mamba3SingleSsdCachesConfig::new_from_block_config(
        model_config.decoder.n_layer,
        batch,
        model_config.decoder.mamba_block.clone(),
    )
    .init(device)
    .into()
}

/// One micro-batched, grad-accumulated step of an all-instruments synthetic phase.
///
/// Broadcasts a post-null cache to the instruments in `instr_input` and runs two grad
/// ticks (select + hold). Doing every instrument at once would hold `instrument_bins * 2`
/// single-tick caches in the autodiff graph — a VRAM blowout — so when
/// `wide_phase_grad_accum` is set the instruments are split into micro-batches, each
/// forward+backward'd and weighted by its share of `n`, and a SINGLE optimizer step is
/// applied: identical to the full-batch mean, bounded memory.
///
/// Returns `(model, summed-loss, [tick2_accs, tick3_accs])` where each accs is
/// `[note_on, note_on_silence, instrument]` averaged over the instruments. `note_loss_scale`
/// selects set-phase (0.) vs wide-silence (1.); `tick3_infinite` selects the finite vs
/// `step_infinite` hold. Takes `model` by value and `optim` by `&mut` so it can be driven
/// from multiple call sites.
fn wide_phase_step(
    mut model: SoftVqVaeModel,
    optim: &mut ModuleOptimizer,
    null_input: &Tensor<2>,
    instr_input: &Tensor<2>,
    note_loss_scale: f32,
    tick3_infinite: bool,
    lr: f64,
    ctx: &PhaseCtx,
) -> (SoftVqVaeModel, f32, [[f32; 3]; 2]) {
    let config = ctx.config;
    // Run the two grad ticks (instrument-select + hold) for the instrument slice
    // `[start, start+m)`. `tick3_infinite` selects the hold flavour (see the tick-3
    // comment below). Returns the (unweighted) loss and the per-tick `[note_on,
    // note_on_silence, instrument]` accuracies. Borrows `&model` (the forward needs no
    // ownership), so the caller keeps it for the step.
    let forward_slice = |model: &SoftVqVaeModel,
                         start: usize,
                         m: usize|
     -> (Tensor<1>, [f32; 3], [f32; 3]) {
        let instr_slice = instr_input.clone().narrow(0, start, m); // [m, io]

        // fresh null step (batch=1, under grad) → broadcast to this slice.
        let enc = build_encoder_caches(ctx.model_config, 1, ctx.train_device);
        let dec = build_decoder_caches(ctx.model_config, 1, ctx.train_device);
        let (.., enc, dec) =
            model.step(null_input.clone(), ctx.clock_step0_train.clone(), enc, dec);
        let enc = crate::utils::cache::broadcast_batch(enc, m);
        let dec = crate::utils::cache::broadcast_batch(dec, m);

        // tick 2: instrument-SELECT — a single `step` out of the broadcast null state
        // (carries the caches). tick 3: the HOLD, in one of two flavours selected by
        // `tick3_infinite`:
        //   • finite (`false`, the set-phase): a normal `step` carrying tick-2's caches —
        //     one extra held tick via the real cache dynamics. Holding an arbitrary
        //     instrument *forever* is OOD (real songs don't repeat a lone instrument tick
        //     to infinity), so the set-phase stays on-data and lets the model learn to
        //     hold instruments from actual sequences.
        //   • infinite (`true`, wide-silence): the constant-input fixed point of feeding
        //     `instr_slice` *forever* (`step_infinite`, cacheless, state-forgetting).
        //     Sustained silence IS data-coherent (rest genuinely persists), and the
        //     cacheless limit gives silence a direct shortcut to the codebook/output
        //     without riding the cache dynamics. This infinite silence-limit is what made
        //     the time-deep `deep-silence` phase redundant.
        let (out2, enc2, dec2) = model.step_regression(
            instr_slice.clone(),
            ctx.clock_step0_train.clone(),
            note_loss_scale,
            enc,
            dec,
            &config.outer_io,
        );
        let out3 = if tick3_infinite {
            model.step_infinite_regression(
                instr_slice.clone(),
                ctx.clock_zeros_train.clone(),
                note_loss_scale,
                &config.outer_io,
            )
        } else {
            let (out3, _enc, _dec) = model.step_regression(
                instr_slice.clone(),
                ctx.clock_step0_train.clone(),
                note_loss_scale,
                enc2,
                dec2,
                &config.outer_io,
            );
            out3
        };
        let loss = out2.loss.clone() + out3.loss.clone();
        // Batch the 6 accuracy reads into one device sync. These synthetic phases are
        // silence/instrument-only (no active notes ever), so the gate×key split's standalone
        // note-on soft acc is gone: both the (formerly "on") and "rest" columns track gate
        // **specificity** (`notes_on_rest_acc`) — silence reconstruction quality, all these
        // probes care about; col 2 stays instrument acc.
        // A Transaction must be homogeneous (the Dispatch transaction dispatches on the first
        // tensor and unwraps the rest as that kind); these are all gradient-free metric fields
        // and must be off the autodiff backend — audited in debug.
        crate::utils::debug_assert_inner(&out2.notes_on_rest_acc);
        let [a2_on, a2_rest, a2_instr, a3_on, a3_rest, a3_instr]: [burn::tensor::TensorData;
            6] = burn::tensor::Transaction::default()
            .register(out2.notes_on_rest_acc.clone())
            .register(out2.notes_on_rest_acc.clone())
            .register(out2.instruments_acc.clone())
            .register(out3.notes_on_rest_acc.clone())
            .register(out3.notes_on_rest_acc.clone())
            .register(out3.instruments_acc.clone())
            .execute()
            .try_into()
            .expect("transaction returned the wrong number of tensors");
        let sc = |d: burn::tensor::TensorData| d.iter::<f32>().next().unwrap();
        let a2 = [sc(a2_on), sc(a2_rest), sc(a2_instr)];
        let a3 = [sc(a3_on), sc(a3_rest), sc(a3_instr)];
        (loss, a2, a3)
    };

    // Batch size = however many instruments were passed in (the full `instrument_bins`,
    // or a `wide_phase_max_batch`-capped subset). The micro-batch cap is recomputed
    // against this `n` so the two knobs compose: `wide_phase_max_batch` bounds the logical
    // batch, grad-accum splits it.
    let n = instr_input.dims()[0];
    let micro = if config.wide_phase_grad_accum {
        ((config.batch_size * config.outer_io.patch_dim) / 3)
            .max(1)
            .min(n)
    } else {
        n
    };

    // Fast path: grad accumulation disabled → a single backward over every instrument,
    // applied directly. No `GradientsAccumulator` is constructed or visited at all —
    // bit-for-bit the original pre-micro-batch path (and the VRAM-heavy one, as intended
    // for this knob).
    if !config.wide_phase_grad_accum {
        let (loss, a2, a3) = forward_slice(&model, 0, n);
        let f32_loss = loss.clone().inner().into_scalar::<f32>().to_f32();
        if f32_loss.is_nan() || f32_loss.is_infinite() {
            panic!("wide-phase (note_loss_scale {note_loss_scale}): NAN or infinite loss");
        }
        let mut grads = loss.backward();
        let grads_params = burn::optim::GradientsParams::from_module(&mut grads, &model);
        model = optim.step(lr, model, grads_params);
        return (model, f32_loss, [a2, a3]);
    }

    // Accumulation path: micro-batch the instruments, weight each by its share of `n`,
    // accumulate, and apply a single optimizer step.
    let mut accumulator = burn::optim::GradientsAccumulator::<SoftVqVaeModel>::new();
    let mut total_loss = 0f32;
    // [tick][on/off/instr], summed weighted by slot count, /n at the end.
    let mut acc_sum = [[0f32; 3]; 2];
    let mut start = 0usize;
    while start < n {
        let m = micro.min(n - start);
        let (loss_raw, a2, a3) = forward_slice(&model, start, m);

        // weight so the accumulated grad == the full-`n` mean.
        let w = m as f32 / n as f32;
        let loss = loss_raw * w;
        let f32_loss = loss.clone().inner().into_scalar::<f32>().to_f32();
        if f32_loss.is_nan() || f32_loss.is_infinite() {
            panic!("wide-phase (note_loss_scale {note_loss_scale}): NAN or infinite loss");
        }
        total_loss += f32_loss;
        for k in 0..3 {
            acc_sum[0][k] += a2[k] * m as f32;
            acc_sum[1][k] += a3[k] * m as f32;
        }

        let mut grads = loss.backward();
        let grads_params = burn::optim::GradientsParams::from_module(&mut grads, &model);
        accumulator.accumulate(&model, grads_params);
        start += m;
    }
    let grads = accumulator.grads();
    model = optim.step(lr, model, grads);

    let inv = 1.0 / n as f32;
    for k in 0..3 {
        acc_sum[0][k] *= inv;
        acc_sum[1][k] *= inv;
    }
    (model, total_loss, acc_sum)
}

/// Cheap forward-only HEALTH PROBE for the synthetic instrument phases, run on the
/// non-autodiff `valid` backend (`model.valid()`) so it builds no autograd graph and
/// applies no optimizer step. Mirrors [`wide_phase_step`]'s two grad ticks (null →
/// broadcast → instrument-select → hold), returning the per-tick `[note_on,
/// note_on_silence, instrument]` accuracies; each caller reduces against its own target.
/// `note_loss_scale` / `tick3_infinite` select set-phase (0., false) vs wide-silence
/// (1., true), matching the trained phase exactly.
fn probe_wide_acc(
    model: &SoftVqVaeModel,
    null_input_v: &Tensor<2>,
    instr_input_v: &Tensor<2>,
    note_loss_scale: f32,
    tick3_infinite: bool,
    ctx: &PhaseCtx,
) -> [[f32; 3]; 2] {
    let config = ctx.config;
    let model_v = model.valid();
    let m = instr_input_v.dims()[0];

    let enc = build_encoder_caches(ctx.model_config, 1, ctx.valid_device);
    let dec = build_decoder_caches(ctx.model_config, 1, ctx.valid_device);
    let (.., enc, dec) =
        model_v.step(null_input_v.clone(), ctx.clock_step0_valid.clone(), enc, dec);
    let enc = crate::utils::cache::broadcast_batch(enc, m);
    let dec = crate::utils::cache::broadcast_batch(dec, m);

    let (out2, enc2, dec2) = model_v.step_regression(
        instr_input_v.clone(),
        ctx.clock_step0_valid.clone(),
        note_loss_scale,
        enc,
        dec,
        &config.outer_io,
    );
    let out3 = if tick3_infinite {
        model_v.step_infinite_regression(
            instr_input_v.clone(),
            ctx.clock_zeros_valid.clone(),
            note_loss_scale,
            &config.outer_io,
        )
    } else {
        let (out3, _enc, _dec) = model_v.step_regression(
            instr_input_v.clone(),
            ctx.clock_step0_valid.clone(),
            note_loss_scale,
            enc2,
            dec2,
            &config.outer_io,
        );
        out3
    };
    // Batch the 6 accuracy reads into one device sync. Silence/instrument-only phases →
    // both note columns track gate specificity (`notes_on_rest_acc`); see `wide_phase_step`.
    crate::utils::debug_assert_inner(&out2.notes_on_rest_acc); // homogeneous-inner Transaction
    let [a2_on, a2_rest, a2_instr, a3_on, a3_rest, a3_instr]: [burn::tensor::TensorData; 6] =
        burn::tensor::Transaction::default()
            .register(out2.notes_on_rest_acc.clone())
            .register(out2.notes_on_rest_acc)
            .register(out2.instruments_acc)
            .register(out3.notes_on_rest_acc.clone())
            .register(out3.notes_on_rest_acc)
            .register(out3.instruments_acc)
            .execute()
            .try_into()
            .expect("transaction returned the wrong number of tensors");
    let sc = |d: burn::tensor::TensorData| d.iter::<f32>().next().unwrap();
    [
        [sc(a2_on), sc(a2_rest), sc(a2_instr)],
        [sc(a3_on), sc(a3_rest), sc(a3_instr)],
    ]
}

/// (b) synthetic instrument "set"-phase — run before EVERY cache reset.
///
/// Re-sharpens the synthetic null→instrument transition until instrument acc ≥
/// `acc_target` (or the `instrument_pretrain_max_iters` cap). This is bad-bias removal
/// that must precede each fresh-null-state reconstruction: it runs once before the (d1)
/// wide-silence phase and once more before the main phase (both start from fresh null
/// caches and must reconstruct an arbitrary instrument selection out of the null state).
/// Per iter, three ticks (max per-step class diversity, instrument-only loss, FINITE
/// hold) driven through [`wide_phase_step`] (`note_loss_scale = 0`, `tick3_infinite =
/// false`). The warmup counter is global (threaded in via `&mut`), so warmup is paid once
/// across all calls. `when` tags the call site in the logs. A no-op when there are no
/// `set_phase_inputs`.
fn run_set_phase(
    mut model: SoftVqVaeModel,
    optim: &mut ModuleOptimizer,
    set_phase_step: &mut usize,
    instr_shuffle: &[usize],
    instr_cursor: &mut usize,
    epoch: usize,
    when: &str,
    acc_target: f32,
    set_phase_inputs: &Option<(Tensor<2>, Tensor<2>)>,
    ctx: &PhaseCtx,
) -> SoftVqVaeModel {
    let config = ctx.config;
    if let Some((null_input, instr_input)) = set_phase_inputs {
        let target = acc_target;
        let mut last_acc = 0.0f32;
        let mut iters_done = 0usize;
        for it in 0..config.instrument_pretrain_max_iters {
            iters_done = it + 1;
            // per-phase warmup on a global counter (never reset per batch).
            let set_lr = warmup_lr(
                config.learning_rate,
                *set_phase_step,
                config.set_phase_warmup_steps,
            );
            // this iteration's instrument batch (full set, or a capped unique subset
            // drawn circularly from the per-epoch shuffle).
            let iter_instr = select_instr_batch(
                instr_input,
                instr_shuffle,
                instr_cursor,
                config.wide_phase_max_batch,
            );
            // set-phase trains instrument only (note_loss_scale = 0); its hold tick is
            // FINITE (`tick3_infinite = false`) — holding an arbitrary instrument forever
            // would be OOD, so it stays on-data.
            let (model_, f32_loss, accs) =
                wide_phase_step(model, optim, null_input, &iter_instr, 0., false, set_lr, ctx);
            model = model_;
            *set_phase_step += 1;

            // instrument acc over the select + hold ticks.
            let a2 = accs[0][2];
            let a3 = accs[1][2];
            last_acc = (a2 + a3) / 2.;

            if it % 10 == 0 && (it > 0 || epoch == 1 || last_acc < target) {
                log::info!(
                    "  set-phase ({when}) it {it}: loss {f32_loss:0>7.4}; instr acc {:0>5.1}% (set {:0>5.1} hold {:0>5.1})",
                    last_acc * 100.,
                    a2 * 100.,
                    a3 * 100.,
                );
            }
            if last_acc >= target {
                break;
            }
        }
        log::info!(
            "e {epoch}: instrument set-phase ({when}): {iters_done} iters → instr acc {:0>6.2}%",
            last_acc * 100.,
        );
    }
    model
}

/// (d1) wide-silence training body, shared by the per-epoch call site and the
/// pre-checkpoint top-up. Trains the all-instruments null→select→hold chain with the
/// silent notes (`note_loss_scale = 1`) and the INFINITE hold (`tick3_infinite = true`) —
/// the sustained-rest fixed point. Converges to `acc_target` or the
/// `wide_silence_phase_max_iters` cap. Returns the model and the last avg (note-on /
/// note-on-silence / instr over both ticks) accuracy so the caller can log it. A no-op
/// (model unchanged, acc 0) when the phase is disabled or there are no `set_phase_inputs`.
fn run_wide_silence_phase(
    mut model: SoftVqVaeModel,
    optim: &mut ModuleOptimizer,
    wide_silence_phase_step: &mut usize,
    instr_shuffle: &[usize],
    instr_cursor: &mut usize,
    epoch: usize,
    when: &str,
    acc_target: f32,
    set_phase_inputs: &Option<(Tensor<2>, Tensor<2>)>,
    ctx: &PhaseCtx,
) -> (SoftVqVaeModel, f32) {
    let config = ctx.config;
    let mut last_acc = 0.0f32;
    if let Some((null_input, instr_input)) = set_phase_inputs {
        if config.wide_silence_phase && config.wide_silence_phase_max_iters > 0 {
            let mut iters_done = 0usize;
            for it in 0..config.wide_silence_phase_max_iters {
                iters_done = it + 1;
                // per-phase warmup on a global counter (never reset per batch).
                let lr = warmup_lr(
                    config.learning_rate,
                    *wide_silence_phase_step,
                    config.wide_silence_phase_warmup_steps,
                );
                // this iteration's instrument batch (full set, or a capped unique subset
                // drawn circularly from the per-epoch shuffle — same cursor the set-phase
                // advanced).
                let iter_instr = select_instr_batch(
                    instr_input,
                    instr_shuffle,
                    instr_cursor,
                    config.wide_phase_max_batch,
                );
                // wide-silence trains the silent notes too (note_loss_scale = 1); its hold
                // tick is INFINITE (`tick3_infinite = true`) — sustained silence is
                // data-coherent and gets a cacheless shortcut.
                let (model_, f32_loss, accs) =
                    wide_phase_step(model, optim, null_input, &iter_instr, 1., true, lr, ctx);
                model = model_;
                *wide_silence_phase_step += 1;

                // avg (note-on/off/instr) acc over both ticks.
                let a2 = (accs[0][0] + accs[0][1] + accs[0][2]) / 3.;
                let a3 = (accs[1][0] + accs[1][1] + accs[1][2]) / 3.;
                last_acc = (a2 + a3) / 2.;

                if it % 10 == 0 && (it > 0 || epoch == 1 || last_acc < acc_target) {
                    log::info!(
                        "  wide-silence-phase ({when}) it {it}: loss {f32_loss:0>7.4}; acc {:0>6.2}% (t2 {:0>5.1} t3 {:0>5.1})",
                        last_acc * 100.,
                        a2 * 100.,
                        a3 * 100.,
                    );
                }
                if last_acc >= acc_target {
                    break;
                }
            }
            log::info!(
                "e {epoch}: wide-silence-phase ({when}): {iters_done} iters → acc {:0>6.2}%",
                last_acc * 100.,
            );
        }
    }
    (model, last_acc)
}

/// Build the (d2) deep-silence forward input + advancing clock on `device` from the
/// null (all-rest, no-instrument) tick row `[1, io_dim]`: repeat it into a `[1,
/// patch_dim, io_dim]` window and, when the clock is enabled, an advancing `[1,
/// patch_dim, clock_dim]` clock (positions `0..patch_dim` — every rest tick is settled,
/// so the clock advances once per tick). This is the whole point of the phase: a
/// forever-silent lane whose clock keeps ticking while the state must keep emitting rest.
fn deep_silence_input_and_clock(
    null_row: &Tensor<2>,
    device: &Device,
    ctx: &PhaseCtx,
) -> (Tensor<3>, Option<Tensor<3>>) {
    let seq = ctx.config.outer_io.patch_dim;
    let input = null_row.clone().unsqueeze_dim::<3>(1).repeat_dim(1, seq); // [1, seq, io]
    let clock = ctx.model_config.common.clock.enabled.then(|| {
        let positions: Vec<usize> = (0..seq).collect();
        crate::auto_encoder::clock::clock_signals(
            &ctx.model_config.common.clock.periods,
            &positions,
            device,
        )
    });
    (input, clock)
}

/// Combined silence-health accuracy for the deep-silence forward output: the mean of the
/// silence gate specificity (`notes_on_rest_acc` — correctly rest) and the instrument
/// accuracy (`instruments_acc` — correctly no-instrument), the two things a forever-
/// silent no-instrument lane must get right. Both metrics are already on the inner
/// backend (`regression_loss` strips them); registers them in one homogeneous sync.
fn deep_silence_acc(output: &RegressionOutputVae) -> f32 {
    crate::utils::debug_assert_inner(&output.notes_on_rest_acc); // homogeneous-inner Transaction
    let [d_rest, d_instr]: [burn::tensor::TensorData; 2] = burn::tensor::Transaction::default()
        .register(output.notes_on_rest_acc.clone())
        .register(output.instruments_acc.clone())
        .execute()
        .try_into()
        .expect("transaction returned the wrong number of tensors");
    let sc = |d: burn::tensor::TensorData| d.iter::<f32>().next().unwrap();
    (sc(d_rest) + sc(d_instr)) / 2.
}

/// (d2) synthetic "deep-silence"-phase — ONE forward iteration in the main-phase mode.
///
/// Runs a single `forward_regression_prefix` over a `[1, patch_dim, io_dim]` all-rest,
/// no-instrument window (advancing clock, `note_loss_scale = 1`) then a backward + step
/// — the chunked/parallel forward path the main phase uses, which the recurrent (d1)
/// wide-silence `step` chain never exercises over a real window. `null_row` is the
/// all-rest no-instrument tick on the train device. Unlike the converge-to-target
/// phases this always does exactly one iteration (the probe decides *whether* to run it).
/// Returns the model and the combined silence-health acc for logging.
fn run_deep_silence_phase(
    mut model: SoftVqVaeModel,
    optim: &mut ModuleOptimizer,
    deep_silence_phase_step: &mut usize,
    epoch: usize,
    when: &str,
    null_row: &Tensor<2>,
    ctx: &PhaseCtx,
) -> (SoftVqVaeModel, f32) {
    let config = ctx.config;
    let (input, clock) = deep_silence_input_and_clock(null_row, ctx.train_device, ctx);
    let enc = build_encoder_caches(ctx.model_config, 1, ctx.train_device);
    let dec = build_decoder_caches(ctx.model_config, 1, ctx.train_device);
    let (output, ..) = model.forward_regression_prefix(
        input,
        clock,
        1.0, // note_loss_scale: train the silent notes (like wide-silence)
        1,   // n_valid (batch = 1)
        enc,
        dec,
        &config.outer_io,
    );
    let acc = deep_silence_acc(&output);
    let f32_loss = output.loss.clone().inner().into_scalar::<f32>().to_f32();
    if f32_loss.is_nan() || f32_loss.is_infinite() {
        panic!("deep-silence-phase ({when}): NAN or infinite loss");
    }
    // per-phase warmup on a global counter (never reset per batch).
    let lr = warmup_lr(
        config.learning_rate,
        *deep_silence_phase_step,
        config.deep_silence_phase_warmup_steps,
    );
    let mut grads = output.loss.backward();
    let grads_params = burn::optim::GradientsParams::from_module(&mut grads, &model);
    model = optim.step(lr, model, grads_params);
    *deep_silence_phase_step += 1;
    log::info!(
        "e {epoch}: deep-silence-phase ({when}): loss {f32_loss:0>7.4}; acc {:0>6.2}% (rest+instr)",
        acc * 100.,
    );
    (model, acc)
}

/// Cheap forward-only HEALTH PROBE for the (d2) deep-silence phase on the non-autodiff
/// `valid` backend (`model.valid()`) — no autograd graph, no step. Mirrors
/// [`run_deep_silence_phase`]'s forward and returns the same combined silence-health acc
/// the per-epoch gate reduces against `deep_silence_phase_acc_target`.
fn probe_deep_silence_acc(model: &SoftVqVaeModel, null_row_v: &Tensor<2>, ctx: &PhaseCtx) -> f32 {
    let config = ctx.config;
    let model_v = model.valid();
    let (input, clock) = deep_silence_input_and_clock(null_row_v, ctx.valid_device, ctx);
    let enc = build_encoder_caches(ctx.model_config, 1, ctx.valid_device);
    let dec = build_decoder_caches(ctx.model_config, 1, ctx.valid_device);
    let (output, ..) = model_v.forward_regression_prefix(
        input,
        clock,
        1.0,
        1,
        enc,
        dec,
        &config.outer_io,
    );
    deep_silence_acc(&output)
}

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

    // The AE's sole lane loader is the loss-hunting `LaneHunter` (constructed below): it
    // selects individual lanes across the whole corpus and parses the songs they need
    // (LRU-cached). `hunt_score_beta = 0` recovers uniform-over-lanes selection, so the old
    // song-streaming uniform loader is gone. The hunter runs in a single background
    // `prefetch_worker` (spawned below) that feeds ready batches into a bounded(2) channel,
    // so the ~200ms parse overlaps the GPU lane-train instead of stalling the main loop.
    // (The shared `midi_reader_worker` / `mini_epoch_builder_worker` live on for the AR
    // trainer, `infer`, and the sanity dumps — a different, song-streaming pipeline.)

    // actual training code
    let () = tokio::task::block_in_place(move || {
        let mut rng = rng;
        let valid_device = train_device.clone().inner();
        let log_dir_str = log_dir.to_string_lossy().to_string();
        let mut log_loss_writer = SummaryWriter::new(&log_dir_str);
        let mut log_acc_writer = SummaryWriter::new(&log_dir_str);

        // load (or init and save) model and optimizer.
        let mut model: SoftVqVaeModel = app_args.load_or_save_model(&model_config, &train_device);
        log::info!("Number of parameters: {}", model.num_params());
        let mut optim = app_args.load_or_save_optim(&config.optimizer, &model);

        // structured metrics (loss + iteration speed), mirroring the burn-mamba examples.
        let mut loss_metric = LossMetric::new();
        let mut iter_speed_metric = IterationSpeedMetric::new();
        let mut metric_meta = MetricMetadata {
            progress: Progress::new(0, 1, None),
            iteration: Some(0),
            lr: Some(config.lr.get_lr(0)),
        };

        // Resume counters from the newest on-disk checkpoint, if the artifacts dir
        // already holds history (the canonical model/optim were loaded above from
        // the canonical copy → that same newest checkpoint). A fresh dir starts at 0.
        let (mut epoch, mut total_batch_iterations) = match app_args.latest_checkpoint() {
            Some((e, s)) => {
                log::info!(
                    "resuming AE from checkpoint e{e}-it{s} (continuing at epoch {})",
                    e + 1
                );
                (e, s)
            }
            None => (0, 0),
        };
        let initial_epoch = epoch;
        let mut checkpoint_timing = tokio::time::Instant::now();
        let mut cleanup_timing = tokio::time::Instant::now();
        // Wall-clock start of THIS process, for the `max_runtime_secs` graceful-restart
        // cap (the RAM-leak mitigation). Resets per process; resume state lives on disk.
        let train_start = tokio::time::Instant::now();

        // SSM caches are built per batch via the module-level `encoder_caches` /
        // `decoder_caches` helpers (shared with the synthetic-phase functions).

        // Per-lane loss "ceiling" tracker, keyed canonically by `(song, channel)`.
        // Phase 1: measurement only — records each lane visit and the checkpoint block
        // plots its high percentiles; selection below stays uniform. Loaded from (and
        // saved to) `lane_scores.csv` so the accumulation survives the periodic restart.
        let lane_scores_path = app_args.artifacts_path.join(format!(
            "{}{}",
            app_args.prefix(),
            crate::cli::LANE_SCORES_FILE
        ));
        // Shared with the background lane-prefetch worker: it locks this only across each
        // in-memory pick, the main loop locks it for the online `record` / sweep / save /
        // percentile reads. A `std::sync::Mutex` (no guard ever crosses an `.await`) is the
        // right tool — the main loop runs in a sync `block_in_place` closure that can't await.
        let lane_scores = Arc::new(Mutex::new(LaneScores::load(&lane_scores_path)));

        // Completion sentinel for the restart loop: written only when the run finishes
        // ALL `num_epochs` (not on a time-limited finalize), so an outer `while` loop can
        // tell "relaunch me" (time finalize, exit 0, no sentinel) from "done" (sentinel
        // present) and stop instead of tight-restarting. Clear any stale one at startup
        // so it reflects only this run.
        let complete_path = app_args
            .artifacts_path
            .join(format!("{}COMPLETE", app_args.prefix()));
        let _ = std::fs::remove_file(&complete_path);
        // emit the "batch_size > 1 disables per-lane tracking" warning at most once.
        let mut warned_lane_score_batch = false;

        // Loss-hunting lane sampler (the AE's sole lane loader): hunts high-loss lanes
        // across the corpus (`hunt_score_beta = 0` ⇒ uniform). Its lane catalog persists
        // next to the scores so a restart resumes without re-parsing.
        let lane_catalog_path = app_args.artifacts_path.join(format!(
            "{}{}",
            app_args.prefix(),
            crate::cli::LANE_CATALOG_FILE
        ));

        // ===== LANE CATALOG + startup LANE SWEEP (forward-only) =====
        // The lane "universe" — every non-empty `(song, channel)`, its patch length and its
        // filename — lives in `lane_catalog`. Load whatever a prior run persisted, then do a
        // PARSE-ONLY full-corpus scan so the catalog is COMPLETE before training starts (the
        // frontier metric + the hunter see the whole corpus from step 0, not lazily). The
        // scan does no forward pass — scoring stays slow-and-deferred to the sweep/training.
        let mut lane_catalog = LaneCatalog::load(&lane_catalog_path);
        crate::auto_encoder::lane_hunter::build_catalog(
            &config.note_sequence_config,
            &config.outer_io,
            crate::MIDI_FILES_PATTERN,
            &mut lane_catalog,
        )
        .expect("failed to build the lane catalog");
        // Echo the catalog's filenames into the score tracker so its CSV carries them too.
        lane_scores
            .lock()
            .expect("lane scores mutex poisoned")
            .merge_names(lane_catalog.names());

        // Optional startup sweep (gated by `lane_sweep_initial`): (re)score the corpus — or
        // a seeded `lane_sweep_limit` subset — on the non-autodiff `valid` backend. The
        // UNBIASED ceiling snapshot, since the during-training samples are selection-biased
        // (hunting) and stale by up to a corpus pass. Plotted under `lane_sweep_*`.
        if config.lane_sweep_initial {
            run_lane_sweep(
                &model.valid(),
                &model_config,
                &config,
                &valid_device,
                &lane_scores,
                &mut lane_catalog,
                &mut log_acc_writer,
                total_batch_iterations,
                epoch * config.batch_size,
            );
            // Persist the freshly-swept scores so the periodic restart resumes them.
            if let Err(e) = lane_scores
                .lock()
                .expect("lane scores mutex poisoned")
                .save(&lane_scores_path)
            {
                log::warn!("failed to save swept lane scores to {lane_scores_path:?}: {e}");
            }
        }
        // Persist the (now-complete, name-carrying) catalog so the hunter below loads the
        // full lane universe, and a restart resumes it even with the sweep off/limited.
        if let Err(e) = lane_catalog.save(&lane_catalog_path) {
            log::warn!("failed to save lane catalog to {lane_catalog_path:?}: {e}");
        }
        // Frontier snapshot now that the catalog is built (and any startup sweep is in).
        log_frontier(
            &lane_catalog,
            &lane_scores.lock().expect("lane scores mutex poisoned"),
            config.max_consecutive_patches,
            &mut log_acc_writer,
            total_batch_iterations,
        );

        let lane_hunter = crate::auto_encoder::lane_hunter::LaneHunter::new(
            crate::MIDI_FILES_PATTERN,
            config.note_sequence_config.clone(),
            config.outer_io.clone(),
            config.hunt_explore_eps,
            config.hunt_score_beta,
            config.hunt_starvation_floor,
            config.hunt_recency_rate,
            config.hunt_unknown_iter_weight,
            config.hunt_song_cache,
            &lane_catalog_path,
        )
        .expect("failed to initialize the lane sampler");

        // Spawn the background lane-prefetch worker (design A): it owns the hunter and feeds
        // ready-to-train batches into a bounded(2) channel, so the ~200ms song parse overlaps
        // the GPU lane-train rather than stalling it. It reads the live scores (locked only per
        // pick) and the current epoch via a shared atomic, kept fresh each batch below (the
        // recency clock `epoch × batch_size` and the read-ceiling both derive from it).
        // Spawned via `Handle::current()` because we're inside `block_in_place` (which keeps
        // the runtime context); the worker runs on another runtime thread.
        let (batch_tx, batch_rx) =
            async_channel::bounded::<Vec<(LaneId, Vec<NotesPatch>)>>(2);
        let shared_epoch = Arc::new(AtomicUsize::new(epoch));
        let _prefetch_handle = tokio::runtime::Handle::current().spawn(lane_hunter.prefetch_worker(
            lane_scores.clone(),
            shared_epoch.clone(),
            config.batch_size,
            config.max_consecutive_patches,
            config.seed ^ 0x1a2e_5c3d_7b9f_4e61,
            batch_tx,
        ));
        // A held-out full song (all 16 channels), reconstructed at each checkpoint. The
        // hunter doesn't stream songs, so `sample_song_path` is REQUIRED: it's loaded
        // once here (fixed & comparable across runs); there's no "first streamed song"
        // fallback any more.
        #[allow(unused_assignments)]
        let mut sample_channels: Option<ChannelsNotes> = None;
        if let Some(sample_path) = &config.sample_song_path {
            let bytes = std::fs::read(sample_path)
                .unwrap_or_else(|e| panic!("sample_song_path {sample_path:?}: {e}"));
            let smf = Smf::parse(&bytes)
                .unwrap_or_else(|e| panic!("sample_song_path {sample_path:?}: parse failed: {e}"))
                .make_static();
            // Match the AE reader's channel convention (unsorted, like the streamed
            // samples) so the fixed sample renders the same way they would. Kept as the
            // raw musical-step `ChannelsNotes`: `reconstruct_song` stack-expands each lane
            // itself (exactly as training), so no `from_single_song` lead-in is prepended.
            let channels_notes =
                smf_to_channels_notes(smf, &config.note_sequence_config, &config.outer_io, false);
            sample_channels = Some(channels_notes);
            log::info!("using fixed reconstruction sample song: {sample_path}");
        } else {
            panic!(
                "AE training requires `sample_song_path` (the held-out reconstruction sample): \
                 the uniform-loader fallback that captured the first streamed song was removed \
                 when the lane hunter became the sole loader"
            );
        }

        // ===== (b) synthetic instrument "set"-phase — constant inputs =====
        //
        // Built once and reused: the null tick `[1, 1, io_dim]` and the
        // all-instruments batch `[instrument_bins, 1, io_dim]` (the null tick's
        // all-rest note encoding paired with the `instrument_bins`-way identity, one
        // row per instrument index, row 0 = no-instrument). The actual set-phase
        // optimization loop runs at the *top of every epoch* (see below) so the
        // null→instrument transition is always sharp before a batch's caches are
        // created. `None` when both consumers are disabled.
        // Single-tick (rank-2) inputs for the recurrent `step` path: null tick
        // `[1, io_dim]` and the all-instruments batch `[instrument_bins, io_dim]`.
        // Shared by the (b) set-phase AND the (d1) wide-silence phase (same null +
        // all-instruments eye), so build them when *either* is enabled.
        // CPU (non-autodiff) tensor data for the constant inputs, built once and then
        // materialized on both the autodiff `train_device` (the gradient phases) and
        // the `valid_device` (the forward-only health probes).
        let set_phase_inputs_data = if config.instrument_pretrain_max_iters > 0
            || (config.wide_silence_phase && config.wide_silence_phase_max_iters > 0)
        {
            let n_instr = config.outer_io.instrument_bins;
            let io_dim = config.outer_io.io_dim();
            let note_width = io_dim - n_instr;

            let null_vec: Tensor<1> =
                SingleTickNotes::new(&config.outer_io).to_tensor(&device, &config.outer_io);
            let null_input_cpu = null_vec.clone().reshape([1, io_dim]);
            let notes_part = null_vec.narrow(0, 0, note_width); // [note_width]
            let notes_b = notes_part.unsqueeze_dim::<2>(0).repeat_dim(0, n_instr); // [n_instr, note_width]
            let instr_eye: Tensor<2> = Tensor::eye(n_instr, &device);
            let instr_eye = instr_eye.cast(notes_b.dtype()); // [n_instr, n_instr]
            let instr_input_cpu = Tensor::cat(vec![notes_b, instr_eye], 1); // [n_instr, io_dim]

            // `device` is flex/CPU (non-autodiff), so `into_data` is allowed here.
            Some((null_input_cpu.into_data(), instr_input_cpu.into_data()))
        } else {
            None
        };
        // Inputs on the autodiff train device (gradient phases).
        let set_phase_inputs: Option<(Tensor<2>, Tensor<2>)> =
            set_phase_inputs_data.as_ref().map(|(null, instr)| {
                (
                    Tensor::from_data(null.clone(), &train_device),
                    Tensor::from_data(instr.clone(), &train_device),
                )
            });
        // Same inputs on the non-autodiff valid device (cheap health probes).
        let set_phase_inputs_valid: Option<(Tensor<2>, Tensor<2>)> =
            set_phase_inputs_data.as_ref().map(|(null, instr)| {
                (
                    Tensor::from_data(null.clone(), &valid_device),
                    Tensor::from_data(instr.clone(), &valid_device),
                )
            });

        // ===== Positional-clock setup (AE clock; see `auto_encoder::clock`) =====
        // Default-disabled ⇒ all clocks are `None` and the model is byte-identical to a
        // no-clock build. When enabled, every encoder/decoder call must feed a
        // width-correct clock. The synthetic instrument/silence phases are
        // position-agnostic lead-in/hold ticks, so they take the phase-0 (lead-in) clock;
        // the main note path advances a per-lane `ClockCursor` (transparent null/instrument
        // ticks do not advance — matching generation's no-duration skip).
        let clock_enabled = model_config.common.clock.enabled;
        let clock_periods = model_config.common.clock.periods.clone();
        let clock_dim = model_config.common.clock.dim();
        let clock_step0_train: Option<Tensor<2>> = clock_enabled.then(|| {
            crate::auto_encoder::clock::clock_signals(&clock_periods, &[0], &train_device)
                .reshape([1, clock_dim])
        });
        let clock_step0_valid: Option<Tensor<2>> = clock_enabled.then(|| {
            crate::auto_encoder::clock::clock_signals(&clock_periods, &[0], &valid_device)
                .reshape([1, clock_dim])
        });
        // Infinite-hold clock: all-zeros. The `step_infinite` fixed point holds a tick
        // forever, so the phase sweeps every value uniformly → the marginal sin/cos is 0
        // for every period (the position-agnostic centroid, NOT phase-0 whose cos is 1).
        let clock_zeros_train: Option<Tensor<2>> =
            clock_enabled.then(|| Tensor::<2>::zeros([1, clock_dim], &train_device));
        let clock_zeros_valid: Option<Tensor<2>> =
            clock_enabled.then(|| Tensor::<2>::zeros([1, clock_dim], &valid_device));

        // Shared, immutable context for the synthetic instrument phases (`wide_phase_step`
        // / `probe_wide_acc` / `run_set_phase` / `run_wide_silence_phase`). Borrows the
        // configs, devices and clocks for the rest of this block.
        let ctx = PhaseCtx {
            config: &config,
            model_config: &model_config,
            train_device: &train_device,
            valid_device: &valid_device,
            clock_step0_train: &clock_step0_train,
            clock_zeros_train: &clock_zeros_train,
            clock_step0_valid: &clock_step0_valid,
            clock_zeros_valid: &clock_zeros_valid,
        };

        // Per-phase warmup step counters: GLOBAL — they persist across batches and
        // are never reset, so each phase pays its warmup once (early) and then runs
        // at full rate. See `set_phase_warmup_steps` / `change_phase_warmup_steps`.
        let mut set_phase_step: usize = 0;
        let mut change_phase_step: usize = 0;
        let mut wide_silence_phase_step: usize = 0;
        let mut deep_silence_phase_step: usize = 0;

        // ===== all-instruments phase: ONE micro-batched, grad-accumulated step =====
        //
        // Shared engine for the (b) set-phase and (d1) wide-silence phase — both
        // broadcast a post-null cache to ALL `instrument_bins` instruments and run two
        // grad ticks (select + hold). Doing that for every instrument at once held
        // `instrument_bins * 2` (~244) single-tick caches in the autodiff graph — far
        // above the main phase's footprint and a VRAM blowout.
        //
        // Instead we split the instruments into micro-batches, run forward+backward on
        // each, accumulate the gradients, and apply a SINGLE optimizer step — so the
        // update is identical to the original full-`instrument_bins` mean, but peak
        // memory is bounded. Each micro-batch's loss is weighted by its share of
        // `instrument_bins` (`m / n_instr`); since every loss term is a mean over the
        // instrument batch, the weighted sum of micro-batch grads equals the grad of
        // the full-batch mean (the batch-1 null step is redone per micro-batch, so its
        // grad accumulates exactly as the single broadcast backward would).
        //
        // Budget: the main phase runs one `forward` over `batch*patch_dim` ticks, which
        // costs ~2/3 of the same ticks done as naive per-tick `step`s. These phases use
        // `step`, so to stay under that footprint we cap the live caches at
        // `batch*patch_dim*2/3`. Each micro-batch holds 2 grad ticks, so at most
        // `batch*patch_dim/3` instruments per backward.
        let n_instr = config.outer_io.instrument_bins;
        // Logical batch per phase iteration: capped by `wide_phase_max_batch` (0 = all
        // instruments). The actual `n`/micro-batch are recomputed inside `wide_phase_step`
        // from the batch it is handed (the full set, or a capped subset); this is just
        // the uncapped reference for the startup log.
        let wide_logical_batch = match config.wide_phase_max_batch {
            None => n_instr,
            Some(x) => x.min(n_instr).max(1),
        };
        let wide_micro_batch = if config.wide_phase_grad_accum {
            ((config.batch_size * config.outer_io.patch_dim) / 3)
                .max(1)
                .min(wide_logical_batch)
        } else {
            wide_logical_batch
        };
        log::info!(
            "all-instruments phases: batch {wide_logical_batch}/{n_instr} instruments (max_batch {:?}), micro-batch {wide_micro_batch} per backward (grad_accum {})",
            config.wide_phase_max_batch,
            config.wide_phase_grad_accum,
        );

        // Per-phase skip schedulers (persist across epochs). One per call site so the
        // set→silence→set repair chain stays coherent: a healthy phase backs off on its
        // own cadence, and an earlier phase running forces the later ones to re-probe.
        let mut gate_set_pre_silence = PhaseGate::new(config.phase_skip_max_epochs);
        let mut gate_wide_silence = PhaseGate::new(config.phase_skip_max_epochs);
        let mut gate_set_pre_deep = PhaseGate::new(config.phase_skip_max_epochs);
        let mut gate_deep_silence = PhaseGate::new(config.phase_skip_max_epochs);
        let mut gate_set_pre_main = PhaseGate::new(config.phase_skip_max_epochs);

        log::info!("starting training loop");
        'outer: loop {
            epoch += 1;
            if epoch > config.num_epochs {
                // Natural completion (all epochs done) — drop the sentinel so the outer
                // restart loop stops instead of relaunching a finished run.
                let _ = std::fs::write(&complete_path, b"done\n");
                break;
            }
            log::info!("---");

            // Per-epoch instrument shuffle for the all-instruments phases' batch
            // selection (when `wide_phase_max_batch` caps below `instrument_bins`).
            // Shuffled ONCE here — not per phase iteration — and the cursor is shared by
            // both all-instruments phases this epoch, so successive iterations draw
            // unique, rotating subsets. No-instrument (index 0) is added separately by
            // `select_instr_batch`, so the pool is just `1..instrument_bins`.
            let mut wide_instr_shuffle: Vec<usize> = (1..config.outer_io.instrument_bins).collect();
            wide_instr_shuffle.shuffle(&mut rng);
            let mut wide_instr_cursor: usize = 0;

            // Set true once any synthetic phase actually runs this epoch, so the later
            // phases re-probe (rather than blind-skip) the weights it just perturbed.
            let mut phase_perturbed = false;

            // (b) set-phase #1 — re-sharpen the null→instrument transition before the
            // (d1) wide-silence phase resets the caches to a fresh null state. Skipped
            // while a valid-backend probe finds the instrument transition at target
            // (unless skipping is disabled, then it runs every epoch as before).
            if config.instrument_pretrain_max_iters > 0 {
                let run = match &set_phase_inputs_valid {
                    _ if config.phase_skip_max_epochs == 0 => true,
                    None => true,
                    Some((null_v, instr_v)) => {
                        if gate_set_pre_silence.take_skip() {
                            log::info!(
                                "e {epoch}: set-phase (pre-silence): skipped (healthy; {} more before re-probe)",
                                gate_set_pre_silence.skip_remaining,
                            );
                            false
                        } else {
                            let instr_probe = select_instr_batch(
                                instr_v,
                                &wide_instr_shuffle,
                                &mut wide_instr_cursor,
                                config.wide_phase_max_batch,
                            );
                            let accs = probe_wide_acc(&model, null_v, &instr_probe, 0., false, &ctx);
                            let acc = (accs[0][2] + accs[1][2]) / 2.;
                            if acc >= config.instrument_pretrain_acc_target {
                                gate_set_pre_silence.record(true);
                                log::info!(
                                    "e {epoch}: set-phase (pre-silence): probe {:0>6.2}% ≥ target → skipped (next {} epoch(s))",
                                    acc * 100.,
                                    gate_set_pre_silence.skip_remaining,
                                );
                                false
                            } else {
                                gate_set_pre_silence.record(false);
                                true
                            }
                        }
                    }
                };
                if run {
                    model = run_set_phase(
                        model,
                        &mut optim,
                        &mut set_phase_step,
                        &wide_instr_shuffle,
                        &mut wide_instr_cursor,
                        epoch,
                        "pre-silence",
                        config.instrument_pretrain_acc_target,
                        &set_phase_inputs,
                        &ctx,
                    );
                    phase_perturbed = true;
                }
            }

            // ===== (d1) synthetic "wide-silence"-phase — re-run each epoch =====
            //
            // Instrument-wide silence: like the set-phase it covers ALL
            // `instrument_bins` instruments (null step → broadcast → per-instrument
            // `step`), but trains SILENCE rather than just the instrument. Three ticks:
            // (1) null, (2) instrument-select with the silent notes TRAINED
            // (`note_loss_scale = 1`, unlike the set-phase which zeroes notes), (3) an
            // INFINITE-HOLD tick — the cacheless `step_infinite` fixed point of holding
            // that silent instrument tick forever — so every instrument learns to
            // sustain rest *indefinitely* after being set. Driven through
            // `wide_phase_step` (`note_loss_scale = 1`): the per-instrument work is
            // micro-batched and the gradient accumulated, so peak VRAM matches the main
            // phase rather than holding all `instrument_bins` steps at once. Converge
            // until the avg (note-on/off/instr) acc over both ticks ≥ target. The
            // infinite-hold tick is the true silence-limit that replaced the separate
            // time-deep "deep-silence" phase.
            // `set_phase_inputs` Some is required (the closure no-ops without it); the
            // train-backend null/instr tensors are read inside `run_wide_silence_phase`,
            // here we only need the `valid`-backend pair for the health probe.
            if let (Some(_), Some((null_v, instr_v))) =
                (&set_phase_inputs, &set_phase_inputs_valid)
            {
                if config.wide_silence_phase && config.wide_silence_phase_max_iters > 0 {
                    let target = config.wide_silence_phase_acc_target;
                    // If set-phase #1 ran this epoch it perturbed the weights → re-probe.
                    if phase_perturbed {
                        gate_wide_silence.force_probe();
                    }
                    let run = if config.phase_skip_max_epochs == 0 {
                        true
                    } else if gate_wide_silence.take_skip() {
                        log::info!(
                            "e {epoch}: wide-silence-phase: skipped (healthy; {} more before re-probe)",
                            gate_wide_silence.skip_remaining,
                        );
                        false
                    } else {
                        let instr_probe = select_instr_batch(
                            instr_v,
                            &wide_instr_shuffle,
                            &mut wide_instr_cursor,
                            config.wide_phase_max_batch,
                        );
                        let accs = probe_wide_acc(&model, null_v, &instr_probe, 1., true, &ctx);
                        let a2 = (accs[0][0] + accs[0][1] + accs[0][2]) / 3.;
                        let a3 = (accs[1][0] + accs[1][1] + accs[1][2]) / 3.;
                        let acc = (a2 + a3) / 2.;
                        if acc >= target {
                            gate_wide_silence.record(true);
                            log::info!(
                                "e {epoch}: wide-silence-phase: probe {:0>6.2}% ≥ target → skipped (next {} epoch(s))",
                                acc * 100.,
                                gate_wide_silence.skip_remaining,
                            );
                            false
                        } else {
                            gate_wide_silence.record(false);
                            true
                        }
                    };
                    if run {
                        let (model_, last_acc) = run_wide_silence_phase(
                            model,
                            &mut optim,
                            &mut wide_silence_phase_step,
                            &wide_instr_shuffle,
                            &mut wide_instr_cursor,
                            epoch,
                            "epoch",
                            config.wide_silence_phase_acc_target,
                            &set_phase_inputs,
                            &ctx,
                        );
                        model = model_;
                        {
                            let mut log_w: HashMap<String, f32> = HashMap::new();
                            log_w.insert("acc".into(), last_acc * 100.);
                            log_acc_writer.add_scalars(
                                "wide_silence",
                                &log_w,
                                total_batch_iterations,
                            );
                        }
                        phase_perturbed = true;
                    }
                }
            }

            // (b) set-phase (pre-deep-silence) — the (d2) deep-silence phase, like
            // wide-silence, starts from a fresh null state and must reconstruct the
            // no-instrument slot, so re-sharpen the null→instrument transition first
            // (wide-silence just before it perturbed the weights). Gated behind
            // `deep_silence_phase` so a disabled deep phase adds no extra set-phase.
            if config.instrument_pretrain_max_iters > 0 && config.deep_silence_phase {
                let run = match &set_phase_inputs_valid {
                    _ if config.phase_skip_max_epochs == 0 => true,
                    None => true,
                    Some((null_v, instr_v)) => {
                        if phase_perturbed {
                            gate_set_pre_deep.force_probe();
                        }
                        if gate_set_pre_deep.take_skip() {
                            log::info!(
                                "e {epoch}: set-phase (pre-deep-silence): skipped (healthy; {} more before re-probe)",
                                gate_set_pre_deep.skip_remaining,
                            );
                            false
                        } else {
                            let instr_probe = select_instr_batch(
                                instr_v,
                                &wide_instr_shuffle,
                                &mut wide_instr_cursor,
                                config.wide_phase_max_batch,
                            );
                            let accs = probe_wide_acc(&model, null_v, &instr_probe, 0., false, &ctx);
                            let acc = (accs[0][2] + accs[1][2]) / 2.;
                            if acc >= config.instrument_pretrain_acc_target {
                                gate_set_pre_deep.record(true);
                                log::info!(
                                    "e {epoch}: set-phase (pre-deep-silence): probe {:0>6.2}% ≥ target → skipped (next {} epoch(s))",
                                    acc * 100.,
                                    gate_set_pre_deep.skip_remaining,
                                );
                                false
                            } else {
                                gate_set_pre_deep.record(false);
                                true
                            }
                        }
                    }
                };
                if run {
                    model = run_set_phase(
                        model,
                        &mut optim,
                        &mut set_phase_step,
                        &wide_instr_shuffle,
                        &mut wide_instr_cursor,
                        epoch,
                        "pre-deep-silence",
                        config.instrument_pretrain_acc_target,
                        &set_phase_inputs,
                        &ctx,
                    );
                    phase_perturbed = true;
                }
            }

            // ===== (d2) synthetic "deep-silence"-phase — one forward iteration =====
            //
            // Forever-silent, no-instrument lanes over a real forward window: one
            // `forward_regression_prefix` over `[1, patch_dim, io_dim]` all-rest,
            // no-instrument ticks with an advancing clock (see `run_deep_silence_phase`).
            // Complements the (d1) wide-silence `step` chain, which never exercises the
            // clock⇄state dynamics of a silent lane over a forward window. Probe-gated
            // per epoch (forced to re-probe if an earlier phase ran); when it runs it does
            // exactly one iteration. `set_phase_inputs` Some is required (it supplies the
            // null tick row); the valid pair drives the health probe.
            if config.deep_silence_phase {
                if let (Some((null_t, _)), Some((null_v, _))) =
                    (&set_phase_inputs, &set_phase_inputs_valid)
                {
                    let target = config.deep_silence_phase_acc_target;
                    if phase_perturbed {
                        gate_deep_silence.force_probe();
                    }
                    let run = if config.phase_skip_max_epochs == 0 {
                        true
                    } else if gate_deep_silence.take_skip() {
                        log::info!(
                            "e {epoch}: deep-silence-phase: skipped (healthy; {} more before re-probe)",
                            gate_deep_silence.skip_remaining,
                        );
                        false
                    } else {
                        let acc = probe_deep_silence_acc(&model, null_v, &ctx);
                        if acc >= target {
                            gate_deep_silence.record(true);
                            log::info!(
                                "e {epoch}: deep-silence-phase: probe {:0>6.2}% ≥ target → skipped (next {} epoch(s))",
                                acc * 100.,
                                gate_deep_silence.skip_remaining,
                            );
                            false
                        } else {
                            gate_deep_silence.record(false);
                            true
                        }
                    };
                    if run {
                        let (model_, acc) = run_deep_silence_phase(
                            model,
                            &mut optim,
                            &mut deep_silence_phase_step,
                            epoch,
                            "epoch",
                            null_t,
                            &ctx,
                        );
                        model = model_;
                        {
                            let mut log_w: HashMap<String, f32> = HashMap::new();
                            log_w.insert("acc".into(), acc * 100.);
                            log_acc_writer.add_scalars(
                                "deep_silence",
                                &log_w,
                                total_batch_iterations,
                            );
                        }
                        phase_perturbed = true;
                    }
                }
            }

            // (b) set-phase #2 — when the wide-silence phase ran it perturbed the
            // null→instrument transition; re-sharpen it again before the main phase
            // creates its own fresh null caches and must reconstruct the instrument.
            // Skipped while a valid-backend probe finds it already at target (forced to
            // re-probe if an earlier phase ran this epoch).
            if config.instrument_pretrain_max_iters > 0 {
                let run = match &set_phase_inputs_valid {
                    _ if config.phase_skip_max_epochs == 0 => true,
                    None => true,
                    Some((null_v, instr_v)) => {
                        // An earlier phase running this epoch perturbed the weights →
                        // force a re-probe instead of a blind skip.
                        if phase_perturbed {
                            gate_set_pre_main.force_probe();
                        }
                        if gate_set_pre_main.take_skip() {
                            log::info!(
                                "e {epoch}: set-phase (pre-main): skipped (healthy; {} more before re-probe)",
                                gate_set_pre_main.skip_remaining,
                            );
                            false
                        } else {
                            let instr_probe = select_instr_batch(
                                instr_v,
                                &wide_instr_shuffle,
                                &mut wide_instr_cursor,
                                config.wide_phase_max_batch,
                            );
                            let accs = probe_wide_acc(&model, null_v, &instr_probe, 0., false, &ctx);
                            let acc = (accs[0][2] + accs[1][2]) / 2.;
                            if acc >= config.instrument_pretrain_acc_target {
                                gate_set_pre_main.record(true);
                                log::info!(
                                    "e {epoch}: set-phase (pre-main): probe {:0>6.2}% ≥ target → skipped (next {} epoch(s))",
                                    acc * 100.,
                                    gate_set_pre_main.skip_remaining,
                                );
                                false
                            } else {
                                gate_set_pre_main.record(false);
                                true
                            }
                        }
                    }
                };
                if run {
                    model = run_set_phase(
                        model,
                        &mut optim,
                        &mut set_phase_step,
                        &wide_instr_shuffle,
                        &mut wide_instr_cursor,
                        epoch,
                        "pre-main",
                        config.instrument_pretrain_acc_target,
                        &set_phase_inputs,
                        &ctx,
                    );
                }
            }

            // Publish the current epoch for the prefetch worker, which uses it to size the
            // silence-skip `read_ceiling` (`4 + (epoch·batch·20)/341`, capped by
            // `max_consecutive_patches`) and to derive the recency clock
            // (`epoch × batch_size` = lanes trained). A couple-batch staleness in the
            // worker's view is harmless for a sampler.
            shared_epoch.store(epoch, Ordering::Relaxed);

            // Assemble this batch's lanes: the background hunter worker has already picked
            // `batch_size` lanes from across the corpus (biased toward the high-loss tail, or
            // uniform when `hunt_score_beta == 0`) and parsed/cached the songs they need, so
            // this just receives the ready batch — the ~200ms parse overlapped the previous
            // GPU step. The held-out sample comes from `sample_song_path`, not here.
            let mut batch_lanes: Vec<(LaneId, Vec<NotesPatch>)> =
                tokio::runtime::Handle::current()
                    .block_on(async { batch_rx.recv().await })
                    .expect("lane prefetch worker closed unexpectedly");

            // Sort the batch's lanes by length (descending) so that, as shorter lanes
            // finish, the still-running lanes are always a contiguous PREFIX. We then run
            // to the LONGEST lane, padding the shorter ones up to it (constant batch width ⇒
            // the per-lane caches stay aligned) and excluding the padding rows from the loss
            // via the valid-prefix count (`forward_regression_prefix`) — instead of
            // truncating every lane to the shortest, which dropped the longer lanes' tails.
            // No-op at `batch_size == 1`.
            batch_lanes.sort_by_key(|(_, lane)| std::cmp::Reverse(lane.len()));

            // Caches live for the whole batch: created here, detached per patch
            // (truncated BPTT over each `patch_dim`-tick window).
            let mut encoder_caches: Mamba3Caches =
                build_encoder_caches(&model_config, config.batch_size, &train_device);
            let mut decoder_caches: Mamba3Caches =
                build_decoder_caches(&model_config, config.batch_size, &train_device);

            // Run to the LONGEST lane in the batch; shorter lanes are padded with their last
            // patch and masked out of the loss (sorted descending above, so the valid lanes
            // at patch `i` are the prefix `[0, n_valid)`).
            let patches_maxlen: usize =
                batch_lanes.iter().map(|(_, lane)| lane.len()).max().unwrap();
            let mut max_patch_index = 1;
            // accumulate this lane-batch's per-iteration RECON-ONLY loss (total − the MI
            // codebook regularizer, see the accumulation site) for the per-lane score
            // (mean over iterations run × the lane's reachable depth). Exact only at
            // `batch_size == 1`, where the batch loss IS the single lane's loss.
            let mut lane_loss_sum = 0f32;
            let mut lane_iters = 0usize;
            // Per-lane positional-clock cursors, advanced across patches (transparent
            // null/instrument ticks don't advance). One per batch element; unused when
            // the AE clock is disabled.
            let mut clock_cursors: Vec<crate::auto_encoder::clock::ClockCursor> =
                vec![Default::default(); batch_lanes.len()];
            for i in 0.. {
                // log::info!("i: {i}");
                // `i` represents patch advancement
                if i >= max_patch_index
                    || i >= patches_maxlen
                    || i >= config.max_consecutive_patches
                {
                    break;
                }
                // debug!("e: {epoch}; it {i}/{patches_maxlen}; creating VRAM notes data");

                let channels_ipatch: Vec<_> = batch_lanes
                    .iter()
                    // pad lanes shorter than `i` with their final patch (masked out of the
                    // loss below via `n_valid`); valid lanes use their real patch `i`.
                    .map(|(_, lane)| {
                        lane[i.min(lane.len() - 1)].to_tensor(&config.outer_io, &device)
                    })
                    .collect();
                let channels_ipatch = Tensor::stack(channels_ipatch, 0);
                assert_eq!(
                    [
                        config.batch_size,
                        config.outer_io.patch_dim,
                        config.outer_io.io_dim()
                    ],
                    channels_ipatch.dims()
                );
                // log::info!("patch dim: {:?}", channels_ipatch.dims());
                // debug!("e: {epoch}; it {i}/{patches_maxlen}; VRAM notes data created");

                // // save quantized tensor
                // use burn::module::Param;
                // #[derive(Module, Debug)]
                // pub struct Model {
                //     pub quantized: Param<Tensor<3>>,
                // }
                // {
                //     use burn_store::{ModuleSnapshot, SafetensorsStore};
                //     log::info!("[{}, {}, {}]", config.batch_size * 16, config.outer_io.patch_dim, config.outer_io.io_dim());
                //     let model = Model {
                //         quantized: Param::from_tensor(channels_ipatch.clone()),
                //     };
                //     let file_path = "/shared/data/harmony_quant";
                //     let mut store = SafetensorsStore::from_file(&format!("{file_path}.safetensors"));
                //     let () = model.save_into(&mut store).unwrap();
                //     log::info!("model saved");
                //     panic!();
                // }

                // TODO: move inputs to the correct device
                assert!(
                    !channels_ipatch.device().is_autodiff(),
                    "uses into_data, autodiff device is not allowed"
                );
                let channels_ipatch = Tensor::from_data(channels_ipatch.into_data(), &train_device);

                // Positional clock `[batch, patch_dim, 2K]` for this patch: per-lane
                // duration-bearing positions (advancing the carried cursors), stacked over
                // the batch. `None` (no concat) when the AE clock is disabled.
                let clock_3: Option<Tensor<3>> = clock_enabled.then(|| {
                    let per: Vec<Tensor<3>> = batch_lanes
                        .iter()
                        .enumerate()
                        .map(|(b, (_, lane))| {
                            let positions = clock_cursors[b]
                                .positions_ticks(&lane[i.min(lane.len() - 1)].patch);
                            crate::auto_encoder::clock::clock_signals(
                                &clock_periods,
                                &positions,
                                &train_device,
                            )
                        })
                        .collect();
                    Tensor::cat(per, 0)
                });

                // Codebook-temperature anneal: override the learned `tau` with the
                // scheduled (geometric) inverse temperature, sharpening the per-tick
                // code assignment so the codebook becomes a more discrete vocabulary for
                // the AR prior. `tau_logit` is set as a frozen constant (the schedule, not
                // the optimizer, drives it); `tau_inv = (-tau_logit).exp() + 1`. This is a
                // legitimate FROZEN PARAMETER (on the train device, by design) — not the
                // gradient-free-metric strip handled by `crate::utils::strip_if` elsewhere.
                // The freeze must be `.no_grad()` on the Param: `Param::from_tensor`
                // re-enables grad tracking on its input tensor (a pre-applied
                // `set_require_grad(false)` is silently undone), and a trainable
                // fresh-`ParamId` param minted every step makes AdamW accumulate a new
                // optimizer-state entry per iteration.
                if config.tau_anneal {
                    let t = (total_batch_iterations as f32 / config.tau_anneal_steps.max(1) as f32)
                        .clamp(0.0, 1.0);
                    let tau_inv =
                        config.tau_inv_start * (config.tau_inv_end / config.tau_inv_start).powf(t);
                    let tau_logit = -((tau_inv - 1.0).max(1e-6)).ln();
                    model.codebook.tau_logit = burn::module::Param::from_tensor(
                        Tensor::from_floats([tau_logit], &train_device),
                    )
                    .no_grad();
                }

                // Valid (non-padding) lanes at this patch step: those still within their own
                // length. Sorted descending above, so they are the prefix `[0, n_valid)`; the
                // padded suffix is excluded from the loss / metrics.
                let n_valid = batch_lanes
                    .iter()
                    .filter(|(_, lane)| i < lane.len())
                    .count();

                // debug!("e: {epoch}; it {i}/{patches_maxlen}; forward regression");
                let (output, encoder_caches_, decoder_caches_) = model.forward_regression_prefix(
                    channels_ipatch,
                    clock_3,
                    1., // note_loss_scale: main training trains the notes
                    n_valid,
                    encoder_caches,
                    decoder_caches,
                    &config.outer_io,
                );
                // Truncate BPTT at the patch boundary: each patch is itself the
                // BPTT window (one forward over `patch_dim` ticks), so detach the
                // carried state between patches.
                encoder_caches = unset_grad_and_detach(encoder_caches_);
                decoder_caches = unset_grad_and_detach(decoder_caches_);

                // Batch every per-step metric read into ONE device sync. Each
                // `into_scalar` is a blocking sync that stalls the GPU pipeline; a
                // `Transaction` registers all the scalars and reads them in a single
                // sync (17→1 per logged step). REGISTRATION ORDER below MUST match the
                // destructuring order. `loss` is clone+`.inner()`'d so the autodiff graph
                // tensor survives for `backward()` further down. Every registered tensor is on
                // the inner backend (metrics from `regression_loss`, loss/tau via `.inner()`) →
                // the Transaction is homogeneous (audited in debug).
                crate::utils::debug_assert_inner(&output.instruments_acc);
                let [
                    d_loss,
                    d_mi_loss,
                    d_notes_on_loss,
                    d_restrike_loss,
                    d_instr_loss,
                    d_acc_instr,
                    d_acc_note_on_active,
                    d_active_on_count,
                    d_acc_note_on_rest,
                    d_rest_on_count,
                    d_acc_note_on_gate_recall,
                    d_gate_recall_count,
                    d_acc_note_on_joint_active,
                    d_acc_note_on_joint_active_count,
                    d_acc_note_on_joint_silent,
                    d_acc_note_on_joint_silent_count,
                    d_acc_note_on_joint_active_settled,
                    d_acc_note_on_joint_active_settled_count,
                    d_acc_note_on_joint_silent_settled,
                    d_acc_note_on_joint_silent_settled_count,
                    d_restrike_recall,
                    d_restrike_recall_count,
                    d_restrike_specificity,
                    d_restrike_specificity_count,
                    d_stack_loss,
                    d_stack_recall,
                    d_stack_recall_count,
                    d_stack_specificity,
                    d_stack_specificity_count,
                    d_codebook_perplexity,
                    d_codebook_tick_perplexity,
                    d_tau_logit,
                ]: [burn::tensor::TensorData; 32] = burn::tensor::Transaction::default()
                    .register(output.loss.clone().inner())
                    .register(output.mi_loss)
                    .register(output.notes_on_loss)
                    .register(output.restrike_loss)
                    .register(output.instruments_loss)
                    .register(output.instruments_acc)
                    .register(output.notes_on_active_acc)
                    .register(output.notes_on_active_count)
                    .register(output.notes_on_rest_acc)
                    .register(output.notes_on_rest_count)
                    .register(output.notes_on_gate_recall)
                    .register(output.notes_on_gate_recall_count)
                    .register(output.notes_on_joint_active_acc)
                    .register(output.notes_on_joint_active_count)
                    .register(output.notes_on_joint_silent_acc)
                    .register(output.notes_on_joint_silent_count)
                    .register(output.notes_on_joint_active_settled_acc)
                    .register(output.notes_on_joint_active_settled_count)
                    .register(output.notes_on_joint_silent_settled_acc)
                    .register(output.notes_on_joint_silent_settled_count)
                    .register(output.restrike_recall)
                    .register(output.restrike_recall_count)
                    .register(output.restrike_specificity)
                    .register(output.restrike_specificity_count)
                    .register(output.stack_loss)
                    .register(output.stack_recall)
                    .register(output.stack_recall_count)
                    .register(output.stack_specificity)
                    .register(output.stack_specificity_count)
                    .register(output.codebook_perplexity)
                    .register(output.codebook_tick_perplexity)
                    .register(model.codebook.tau_logit.val().inner())
                    .execute()
                    .try_into()
                    .expect("transaction returned the wrong number of tensors");
                // Each metric is a size-1 tensor; pull its single f32 out (the iterator
                // converts from the stored dtype, so dev-f16 is handled transparently).
                let scalar = |d: burn::tensor::TensorData| d.iter::<f32>().next().unwrap();

                let f32_loss = scalar(d_loss);
                let f32_mi_loss = scalar(d_mi_loss);
                // Lane score accumulates the RECON-ONLY loss (total − regularizer): the MI
                // term is a global codebook statistic (~lane-independent, and ≤ 0 with
                // usage ≥ sharpness), so keeping it in the score pushes learned lanes below
                // the hunter's starvation floor (weight `(score+floor).max(1e-6)^beta` ≈ 0
                // ⇒ never re-checked) and lets the negative regularizer mask real recon
                // error ("total ≈ 0" ≠ learned). Recon-only is a sum of BCE/NLL terms,
                // all ≥ 0, so "score 0 = fully reconstructs" stays exact. Must match
                // `sweep_losses` (both feed the same `LaneScores`).
                lane_loss_sum += f32_loss - f32_mi_loss;
                lane_iters += 1;
                let f32_notes_on_loss = scalar(d_notes_on_loss);
                let f32_restrike_loss = scalar(d_restrike_loss);
                let f32_instr_loss = scalar(d_instr_loss);
                let f32_acc_instr = scalar(d_acc_instr);
                // `on*`: gate×key KEY-head confidence on sounding keys only (active fingers),
                // undiluted by the gate / rest slots.
                let f32_acc_note_on_active = scalar(d_acc_note_on_active);
                // active-finger count: when 0 (an all-rest batch), the active-acc
                // above is undefined and must NOT be logged as 0% (it would pollute
                // the trend with spurious zeros).
                let f32_active_on_count = scalar(d_active_on_count);
                // `sil*`: gate specificity on rest fingers (gate correctly off on silence).
                let f32_acc_note_on_rest = scalar(d_acc_note_on_rest);
                let f32_rest_on_count = scalar(d_rest_on_count);
                // gate RECALL: σ(gate) on active fingers (did the gate fire for sounding
                // fingers) — the omission-detection signal. `*_count == 0` (all-rest batch)
                // ⇒ undefined, skip logging (same mechanic as on*/sil*).
                let f32_acc_note_on_gate_recall = scalar(d_acc_note_on_gate_recall);
                let f32_gate_recall_count = scalar(d_gate_recall_count);
                // per-tick JOINT correctness (every finger + instrument argmax-correct;
                // ≈ p^fingers, far stricter than the per-finger means), split by tick
                // population: `active` over note-bearing ticks (catches missed notes),
                // `silent` over all-rest ticks (catches the F-way silence accumulation).
                // The frontier gate advances on the WORSE of the two (their min), so both
                // bad silence and missed notes block it; a single all-ticks rate would be
                // silence-dominated and PASS a missed-notes lane.
                let f32_acc_note_on_joint_active = scalar(d_acc_note_on_joint_active);
                let f32_acc_note_on_joint_silent = scalar(d_acc_note_on_joint_silent);
                // Tick-population counts: `act`/`sil` are vacuously 100% when their
                // population is empty (active==0 on a pure-silence patch, the common
                // case). Used to print "--" / skip logging, NOT to gate the frontier —
                // there the vacuous 1.0 is intentional (the `min` falls to the other
                // half). Mirrors the on*/sil* count mechanic.
                let f32_acc_note_on_joint_active_count = scalar(d_acc_note_on_joint_active_count);
                let f32_acc_note_on_joint_silent_count = scalar(d_acc_note_on_joint_silent_count);
                let f32_acc_note_on_joint =
                    f32_acc_note_on_joint_active.min(f32_acc_note_on_joint_silent);
                // SETTLED-tick joint correctness (per musical step = what renders): the
                // apples-to-apples number vs pre-stack runs. The all-tick versions above are
                // inflated by the easy stack-continuation ticks; these count only the last
                // tick of each clock run. `*_count == 0` ⇒ skip logging (vacuous 1.0).
                let f32_acc_note_on_joint_active_settled = scalar(d_acc_note_on_joint_active_settled);
                let f32_acc_note_on_joint_active_settled_count =
                    scalar(d_acc_note_on_joint_active_settled_count);
                let f32_acc_note_on_joint_silent_settled = scalar(d_acc_note_on_joint_silent_settled);
                let f32_acc_note_on_joint_silent_settled_count =
                    scalar(d_acc_note_on_joint_silent_settled_count);
                // restrike head: recall (of true re-strikes, the fraction predicted —
                // the honest #4 collapse guard) and specificity, each over active
                // fingers. The *_count == 0 cases (no active re-strike / no active
                // sustain in the batch) leave the metric undefined → skip when logging.
                let f32_restrike_recall = scalar(d_restrike_recall);
                let f32_restrike_recall_count = scalar(d_restrike_recall_count);
                let f32_restrike_specificity = scalar(d_restrike_specificity);
                let f32_restrike_specificity_count = scalar(d_restrike_specificity_count);
                // stack-bit head: loss + recall (of true stack/frozen ticks, the fraction
                // predicted — the collapse guard) and specificity over non-stack ticks.
                // `*_count == 0` (a patch with no stack / no normal ticks) ⇒ skip logging.
                let f32_stack_loss = scalar(d_stack_loss);
                let f32_stack_recall = scalar(d_stack_recall);
                let f32_stack_recall_count = scalar(d_stack_recall_count);
                let f32_stack_specificity = scalar(d_stack_specificity);
                let f32_stack_specificity_count = scalar(d_stack_specificity_count);
                let f32_codebook_perplexity = scalar(d_codebook_perplexity);
                // per-tick assignment perplexity: the sharpness / AR-difficulty readout
                // (healthy = usage ppl ≫ tick ppl; `codebook_sharpness_weight` pushes it down).
                let f32_codebook_tick_perplexity = scalar(d_codebook_tick_perplexity);
                // sigmoid(tau_logit)^-1 == the inverse temperature actually used.
                let f32_tau_inv = {
                    let tau_logit = scalar(d_tau_logit);
                    (-tau_logit).exp() + 1.
                };
                if f32_loss.is_nan() || f32_loss.is_infinite() {
                    panic!(
                        "e: {epoch}; it {}/{patches_maxlen}: NAN or infinite loss",
                        i + 1
                    );
                }
                let loss: Tensor<1> = output.loss;
                assert_eq!([1], loss.dims());

                // Advance the curriculum frontier on the per-tick JOINT correctness — the
                // fraction of ticks fully reconstructed (every finger + instrument argmax
                // -correct) — gated on the WORSE of the note-bearing and silent populations
                // (`min`). This replaced the product of per-finger means, which hid F-way
                // accumulation (an 8-finger lane at 90% per-finger rest acc ≈ 45% clean
                // ticks yet passed); but an all-ticks joint is silence-dominated and would
                // PASS a lane that nails silence while missing every note (low `on*`). The
                // min requires BOTH: bad silence drops `silent`, missed notes drop `active`.
                // Honest but much stricter (0.85 ⇒ per-finger ≈ 0.98), so the frontier
                // advances slowly — by design, so noisy lanes don't unlock new patches.
                if f32_acc_note_on_joint >= config.frontier_joint_acc_target {
                    max_patch_index += 1;
                }

                // debug!("e: {epoch}; it {i}/{patches_maxlen}; calculating gradients");
                let mut grads = loss.backward();

                use burn::optim::GradientsParams;
                let grads_params = GradientsParams::from_module(&mut grads, &model);
                // let grads_len = grads_params.len();
                // log::info!("grads_len: {grads_len}");

                // per-step learning rate from the schedule (warmup + cosine decay).
                // `total_batch_iterations` is the global, 0-indexed optimizer step.
                let lr = config.lr.get_lr(total_batch_iterations);

                // tensorboard logging
                {
                    let mut log_loss_write: HashMap<String, f32> = HashMap::new();
                    let mut log_acc_write: HashMap<String, f32> = HashMap::new();
                    log_loss_write.insert("loss".into(), f32_loss);
                    log_loss_write.insert("loss_mi".into(), f32_mi_loss);
                    log_loss_write.insert("loss_notes_on".into(), f32_notes_on_loss);
                    log_loss_write.insert("loss_restrike".into(), f32_restrike_loss);
                    log_loss_write.insert("loss_instr".into(), f32_instr_loss);
                    log_acc_write.insert("acc_instr".into(), f32_acc_instr * 100.);
                    // skip count==0 batches so the active/silence/restrike trends aren't polluted.
                    if f32_active_on_count > 0. {
                        log_acc_write
                            .insert("acc_note_on_active".into(), f32_acc_note_on_active * 100.);
                    }
                    if f32_rest_on_count > 0. {
                        log_acc_write
                            .insert("acc_note_on_silence".into(), f32_acc_note_on_rest * 100.);
                    }
                    // gate recall (active-finger detection) — the omission-detection signal.
                    if f32_gate_recall_count > 0. {
                        log_acc_write.insert(
                            "acc_note_on_gate_recall".into(),
                            f32_acc_note_on_gate_recall * 100.,
                        );
                    }
                    // per-tick joint correctness: the gated `min` is always defined →
                    // always logged (`acc_note_on_joint` is the frontier gate metric).
                    // The `active`/`silent` halves are vacuously 100% on an empty
                    // population (pure-silence patch ⇒ no note-bearing ticks), so skip
                    // those — count==0 — to keep the trend clean, same as on*/sil*.
                    log_acc_write
                        .insert("acc_note_on_joint".into(), f32_acc_note_on_joint * 100.);
                    if f32_acc_note_on_joint_active_count > 0. {
                        log_acc_write.insert(
                            "acc_note_on_joint_active".into(),
                            f32_acc_note_on_joint_active * 100.,
                        );
                    }
                    if f32_acc_note_on_joint_silent_count > 0. {
                        log_acc_write.insert(
                            "acc_note_on_joint_silent".into(),
                            f32_acc_note_on_joint_silent * 100.,
                        );
                    }
                    // settled-tick joint (per musical step) — comparable across reps.
                    if f32_acc_note_on_joint_active_settled_count > 0. {
                        log_acc_write.insert(
                            "acc_note_on_joint_active_settled".into(),
                            f32_acc_note_on_joint_active_settled * 100.,
                        );
                    }
                    if f32_acc_note_on_joint_silent_settled_count > 0. {
                        log_acc_write.insert(
                            "acc_note_on_joint_silent_settled".into(),
                            f32_acc_note_on_joint_silent_settled * 100.,
                        );
                    }
                    // restrike recall is the honest #4 collapse guard (mostly-zeros target);
                    // specificity is its complement. Both only over active fingers.
                    if f32_restrike_recall_count > 0. {
                        log_acc_write
                            .insert("acc_restrike_recall".into(), f32_restrike_recall * 100.);
                    }
                    if f32_restrike_specificity_count > 0. {
                        log_acc_write.insert(
                            "acc_restrike_specificity".into(),
                            f32_restrike_specificity * 100.,
                        );
                    }
                    // stack-bit head: loss always logged; recall (true frozen ticks
                    // predicted — the collapse guard) and specificity skipped when their
                    // population is empty (no stack / no normal ticks in the patch).
                    log_loss_write.insert("loss_stack".into(), f32_stack_loss);
                    if f32_stack_recall_count > 0. {
                        log_acc_write.insert("acc_stack_recall".into(), f32_stack_recall * 100.);
                    }
                    if f32_stack_specificity_count > 0. {
                        log_acc_write.insert(
                            "acc_stack_specificity".into(),
                            f32_stack_specificity * 100.,
                        );
                    }

                    let mut log_codebook_write: HashMap<String, f32> = HashMap::new();
                    log_codebook_write.insert("perplexity".into(), f32_codebook_perplexity);
                    log_codebook_write
                        .insert("tick_perplexity".into(), f32_codebook_tick_perplexity);
                    log_codebook_write.insert("tau_inv".into(), f32_tau_inv);
                    log_codebook_write.insert("lr".into(), lr as f32);

                    log_loss_writer.add_scalars("loss", &log_loss_write, total_batch_iterations);
                    log_acc_writer.add_scalars("acc", &log_acc_write, total_batch_iterations);
                    log_acc_writer.add_scalars(
                        "codebook",
                        &log_codebook_write,
                        total_batch_iterations,
                    );
                    // note: tensorboard flush may be delayed
                }

                // structured loss / iteration-speed metrics (burn-mamba style).
                metric_meta.iteration = Some(total_batch_iterations + 1);
                metric_meta.lr = Some(lr);
                metric_meta.progress.items_processed += 1;
                loss_metric.update(&LossInput::new(loss.clone()), &metric_meta);
                iter_speed_metric.update(&(), &metric_meta);
                // active note-on acc (`on*`) and its silence complement (`sil*`), or
                // "--" when that half is empty (count==0) for this batch.
                let on_active_str = if f32_active_on_count > 0. {
                    format!("{:0>5.1}%", f32_acc_note_on_active * 100.)
                } else {
                    "------".to_string()
                };
                // gate recall (active-finger detection), grouped with the `on` (key) metric.
                let gate_recall_str = if f32_gate_recall_count > 0. {
                    format!("{:0>5.1}%", f32_acc_note_on_gate_recall * 100.)
                } else {
                    "------".to_string()
                };
                let on_silence_str = if f32_rest_on_count > 0. {
                    format!("{:0>5.1}%", f32_acc_note_on_rest * 100.)
                } else {
                    "------".to_string()
                };
                // `act`/`sil` (the joint halves) are vacuously 100% on an empty
                // population — print "--" instead, same as on*/sil* above. A
                // pure-silence patch shows `act --`; `joint*` (the min) stays real.
                let joint_act_str = if f32_acc_note_on_joint_active_count > 0. {
                    format!("{:0>5.1}%", f32_acc_note_on_joint_active * 100.)
                } else {
                    "------".to_string()
                };
                let joint_sil_str = if f32_acc_note_on_joint_silent_count > 0. {
                    format!("{:0>5.1}%", f32_acc_note_on_joint_silent * 100.)
                } else {
                    "------".to_string()
                };
                log::info!(
                    "e {epoch}/{}; it {:0>2}/{patches_maxlen:0>2}; loss {:0>7.4}; instr {:0>5.1}%; on {on_active_str}:{joint_act_str} gate {gate_recall_str}; sil {on_silence_str}:{joint_sil_str}",
                    config.num_epochs,
                    i + 1,
                    loss_metric.value().current(),
                    f32_acc_instr * 100.,
                );

                {
                    let in_proj = model.encoder.in_proj.weight.val().inner();
                    san(&in_proj);
                }

                // Update the model using the optimizer.
                model = optim.step(lr, model, grads_params);

                {
                    let in_proj = model.encoder.in_proj.weight.val().inner();
                    san(&in_proj);
                }

                total_batch_iterations += 1;

                drop(loss);

                if cleanup_timing.elapsed() > std::time::Duration::from_secs(30) {
                    cleanup_timing = tokio::time::Instant::now();
                    // let () = AutoB::graph_cleanup();
                    // let () = AutoB::sync(&train_device);
                    // let () = AutoB::memory_cleanup(&train_device);
                    log_loss_writer.flush(); // ensure the tensorboard log is sometimes flushed
                    log_acc_writer.flush(); // ensure the tensorboard log is sometimes flushed
                }
            }

            // Record this lane-batch's per-lane loss score (canonical `(song, channel)`
            // key). Attribution is exact only when `batch_size == 1` (the batch loss is
            // the single lane's loss); for larger batches the forward returns one
            // batch-mean, so per-lane disaggregation would be needed — skip with a
            // one-time warning instead of mis-attributing.
            if lane_iters > 0 {
                if config.batch_size == 1 {
                    let max_iters = patches_maxlen.min(config.max_consecutive_patches);
                    let mean_loss = lane_loss_sum / lane_iters as f32;
                    let (lane_id, _) = &batch_lanes[0];
                    // `lane_iters` = patches actually run this visit (the 85%-gated reach) ⇒
                    // `unreached = max_iters − lane_iters`, the locked tail the unknown-iter
                    // bonus funds + the frontier shortfall. This is the only `visits`/
                    // `last_seen_step`-bumping path (the sweep uses `record_sweep`); the
                    // stamp is the lanes-trained clock (`epoch × batch_size`), the recency
                    // bonus's time base — NOT optimizer steps.
                    lane_scores.lock().expect("lane scores mutex poisoned").record(
                        *lane_id,
                        mean_loss,
                        max_iters,
                        lane_iters,
                        epoch * config.batch_size,
                    );
                } else if !warned_lane_score_batch {
                    warned_lane_score_batch = true;
                    log::warn!(
                        "per-lane loss tracking is disabled at batch_size {} (>1): the forward \
                         returns a single batch-mean loss; per-lane disaggregation is needed",
                        config.batch_size,
                    );
                }
            }

            // ===== (c) synthetic instrument "change"-phase (end of batch) =====
            //
            // Start from the just-computed end-of-batch SSM state (each slot holds
            // its lane's current instrument) and take one step on a synthetic tick
            // whose instrument is a *different* random instrument of the same family
            // (drum→drum, non-drum→non-drum), no notes. Training the reconstruction
            // to emit the new instrument forces `z` to *override* the state-held
            // instrument — the counterpart to (b), which only taught setting it from
            // the null state. The end-of-batch caches already carry per-slot state
            // at batch=`batch_size`, so this is a single batched step (one random
            // target per slot → per-step class diversity); no cache split needed.
            // The caches are detached (truncated BPTT), so the change step only
            // trains model params, using the state as a fixed starting point.
            if config.instrument_change_phase {
                // per slot: current instrument (constant per lane) → a different one
                // of the same family, as a no-notes tick.
                let change_rows: Vec<Tensor<1>> = batch_lanes
                    .iter()
                    .map(|(_, lane)| {
                        let current = lane
                            .iter()
                            .flat_map(|patch| patch.patch.iter())
                            .find_map(|tick| tick.get_instrument());
                        let new_idx = pick_changed_instrument(current, &mut rng);
                        let mut tick = SingleTickNotes::new(&config.outer_io);
                        tick.set_instrument(Some(new_idx));
                        tick.to_tensor(&device, &config.outer_io)
                    })
                    .collect();
                // single-tick (rank-2) batch for the recurrent `step` path.
                let change_input = Tensor::stack::<2>(change_rows, 0); // [batch_size, io_dim]
                let change_input: Tensor<2> =
                    Tensor::from_data(change_input.into_data(), &train_device);

                let (output, _enc, _dec) = model.step_regression(
                    change_input,
                    clock_step0_train.clone(),
                    0., // note_loss_scale: change-phase ticks carry no notes (keep instr + reg)
                    encoder_caches,
                    decoder_caches,
                    &config.outer_io,
                );
                // Batch the loss + instr-acc reads into one device sync (was 2). Both inner →
                // homogeneous Transaction (audited in debug).
                crate::utils::debug_assert_inner(&output.instruments_acc);
                let [d_loss, d_acc]: [burn::tensor::TensorData; 2] =
                    burn::tensor::Transaction::default()
                        .register(output.loss.clone().inner())
                        .register(output.instruments_acc)
                        .execute()
                        .try_into()
                        .expect("transaction returned the wrong number of tensors");
                let sc = |d: burn::tensor::TensorData| d.iter::<f32>().next().unwrap();
                let f32_loss = sc(d_loss);
                let f32_acc = sc(d_acc);
                if f32_loss.is_nan() || f32_loss.is_infinite() {
                    panic!("instrument change-phase e{epoch}: NAN or infinite loss");
                }

                // per-phase warmup on a global counter (never reset per batch).
                let lr = warmup_lr(
                    config.learning_rate,
                    change_phase_step,
                    config.change_phase_warmup_steps,
                );
                let mut grads = output.loss.backward();
                let grads_params = burn::optim::GradientsParams::from_module(&mut grads, &model);
                model = optim.step(lr, model, grads_params);
                change_phase_step += 1;

                {
                    let mut log_change_write: HashMap<String, f32> = HashMap::new();
                    log_change_write.insert("loss_instr".into(), f32_loss);
                    log_change_write.insert("acc_instr".into(), f32_acc * 100.);
                    log_acc_writer.add_scalars("change", &log_change_write, total_batch_iterations);
                }
                log::info!(
                    "e {epoch}: instrument change-phase: loss {f32_loss:0>7.4}; instr acc {:0>6.2}%",
                    f32_acc * 100.,
                );
            }

            // Periodically checkpoint model + optimizer and emit a
            // reconstruction sample (.mid) so quality can be watched.
            if checkpoint_timing.elapsed() > std::time::Duration::from_secs(config.checkpoint_secs)
                || epoch == initial_epoch + 1
                || epoch == config.num_epochs
            {
                // Right before persisting, run an extra wide-silence THEN set-phase at
                // the elevated `checkpoint_phase_acc_target`. Deactivated lanes are never
                // seen by the main phase — only by these synthetic phases — so without a
                // fresh pre-save top-up the saved weights let them drift into a spurious
                // instrument and notes at sampled reconstruction/generation. Wide-silence
                // first (it resets caches to a fresh null and trains the sustained-rest
                // fixed point), then the set-phase re-sharpens the null→instrument
                // transition the wide-silence pass perturbed — same order as the per-epoch
                // silence→set repair chain. Same iteration caps as the per-epoch phases;
                // only the target is higher. Reuses this epoch's instrument rotation; the
                // global phase steps make these quick top-ups (converge early once at
                // target).
                {
                    let (model_, _acc) = run_wide_silence_phase(
                        model,
                        &mut optim,
                        &mut wide_silence_phase_step,
                        &wide_instr_shuffle,
                        &mut wide_instr_cursor,
                        epoch,
                        "checkpoint",
                        config.checkpoint_phase_acc_target,
                        &set_phase_inputs,
                        &ctx,
                    );
                    model = model_;
                }
                model = run_set_phase(
                    model,
                    &mut optim,
                    &mut set_phase_step,
                    &wide_instr_shuffle,
                    &mut wide_instr_cursor,
                    epoch,
                    "checkpoint",
                    config.checkpoint_phase_acc_target,
                    &set_phase_inputs,
                    &ctx,
                );
                // (d2) deep-silence runs MANDATORILY before every checkpoint (one forward
                // iteration), so forever-silent no-instrument lanes are pinned over a full
                // window in the saved weights — then a final set-phase re-sharpens the
                // null→instrument transition the deep pass may have perturbed, matching the
                // per-epoch set→deep→set bracket.
                if config.deep_silence_phase {
                    if let Some((null_t, _)) = &set_phase_inputs {
                        let (model_, _acc) = run_deep_silence_phase(
                            model,
                            &mut optim,
                            &mut deep_silence_phase_step,
                            epoch,
                            "checkpoint",
                            null_t,
                            &ctx,
                        );
                        model = model_;
                    }
                    model = run_set_phase(
                        model,
                        &mut optim,
                        &mut set_phase_step,
                        &wide_instr_shuffle,
                        &mut wide_instr_cursor,
                        epoch,
                        "checkpoint (post-deep)",
                        config.checkpoint_phase_acc_target,
                        &set_phase_inputs,
                        &ctx,
                    );
                }
                // checkpoint into fresh per-step binaries (kept as history)
                // rather than overwriting the fixed model/optim files, and
                // persist the step that drives the LR schedule (resume).
                let ckpt = format!("e{epoch}-it{total_batch_iterations}");
                app_args.save_model_as(&format!("model-{ckpt}"), &model);
                app_args.save_optim_as(&format!("optim-{ckpt}"), &optim);
                app_args.save_step(total_batch_iterations);
                // Mirror this newest checkpoint into the canonical model/optim,
                // then drop the oldest history beyond the configured limit (the
                // newest, just copied, is never pruned).
                app_args.update_canonical(&ckpt);
                app_args.prune_checkpoints(config.checkpoint_history_limit);

                // On the very first checkpoint, also emit the ground-truth
                // quantized song so the reconstructions can be compared
                // side-by-side against the actual (quantized) input.
                if epoch == initial_epoch + 1 {
                    crate::utils::auto_encode::emit_quantized_song(
                        sample_channels.as_ref().unwrap(),
                        &config.note_sequence_config,
                        &app_args
                            .artifacts_path
                            .join(format!("{}quantized-song", app_args.prefix())),
                    );
                }

                let sample_dir = app_args
                    .artifacts_path
                    .join(format!("{}sample-{ckpt}", app_args.prefix()));
                crate::utils::auto_encode::reconstruct_song(
                    &model.valid(),
                    &model_config,
                    sample_channels.as_ref().unwrap(),
                    &config.outer_io,
                    &config.note_sequence_config,
                    &valid_device,
                    &sample_dir,
                    &mut rng,
                );
                log::info!("saved reconstruction sample to {sample_dir:?}");

                // Optional per-checkpoint sweep (gated by `lane_sweep_at_checkpoint`):
                // refresh the unbiased `lane_sweep_*` ceiling against the just-checkpointed
                // weights. Reseeds from `lane_sweep_seed`, so a `lane_sweep_limit`ed sweep
                // revisits the same subset every checkpoint. Run before the `lane_ceiling`
                // logging below so the latter reflects the freshly-swept scores.
                if config.lane_sweep_at_checkpoint {
                    run_lane_sweep(
                        &model.valid(),
                        &model_config,
                        &config,
                        &valid_device,
                        &lane_scores,
                        &mut lane_catalog,
                        &mut log_acc_writer,
                        total_batch_iterations,
                        epoch * config.batch_size,
                    );
                }

                // Per-lane loss "ceiling" curve: high percentiles of per-lane mean loss
                // across every lane seen so far (the accuracy floor ↔ loss ceiling). An
                // old lane's score reflects an older model, so this lags by up to ~one
                // corpus pass — it's a trend indicator, not an instantaneous snapshot.
                // Also logs the score (mean_loss × reachable depth) percentiles, the
                // Phase-2 sampling key, for comparison. Snapshot under one brief lock.
                {
                    let scores = lane_scores.lock().expect("lane scores mutex poisoned");
                    if !scores.is_empty() {
                        let qs = [0.50, 0.90, 0.95, 0.99, 1.0];
                        let labels = ["p50", "p90", "p95", "p99", "max"];
                        let loss_pcts = scores.mean_loss_percentiles(&qs);
                        let score_pcts = scores.score_percentiles(&qs);
                        let mut ceil_w: HashMap<String, f32> = HashMap::new();
                        for (l, v) in labels.iter().zip(loss_pcts.iter()) {
                            ceil_w.insert((*l).to_string(), *v);
                        }
                        ceil_w.insert("lanes_seen".into(), scores.len() as f32);
                        log_acc_writer.add_scalars("lane_ceiling", &ceil_w, total_batch_iterations);
                        let mut score_w: HashMap<String, f32> = HashMap::new();
                        for (l, v) in labels.iter().zip(score_pcts.iter()) {
                            score_w.insert((*l).to_string(), *v);
                        }
                        log_acc_writer.add_scalars("lane_score", &score_w, total_batch_iterations);
                        log::info!(
                            "lane ceiling (mean-loss) p50/p90/p95/p99/max = {:0>6.3}/{:0>6.3}/{:0>6.3}/{:0>6.3}/{:0>6.3} over {} lanes",
                            loss_pcts[0],
                            loss_pcts[1],
                            loss_pcts[2],
                            loss_pcts[3],
                            loss_pcts[4],
                            scores.len(),
                        );
                    }
                }
                // Corpus-wide training-frontier snapshot (catalog just refreshed by the
                // optional sweep; the online records advanced the trained depths).
                log_frontier(
                    &lane_catalog,
                    &lane_scores.lock().expect("lane scores mutex poisoned"),
                    config.max_consecutive_patches,
                    &mut log_acc_writer,
                    total_batch_iterations,
                );
                // Persist the ceiling accumulation so the periodic restart resumes it.
                if let Err(e) = lane_scores
                    .lock()
                    .expect("lane scores mutex poisoned")
                    .save(&lane_scores_path)
                {
                    log::warn!("failed to save lane scores to {lane_scores_path:?}: {e}");
                }
                // Persist the lane catalog (the full, name-carrying `lane_catalog`, built up
                // front + merged by the sweep) so a restart resumes the whole lane universe
                // with its filenames. (The hunter's own copy lacks names, so don't save it.)
                if let Err(e) = lane_catalog.save(&lane_catalog_path) {
                    log::warn!("failed to save lane catalog to {lane_catalog_path:?}: {e}");
                }

                checkpoint_timing = tokio::time::Instant::now();

                // Graceful finalize for the RAM-leak mitigation: now that a fresh
                // checkpoint (model/optim/step + lane scores) is on disk, exit if this
                // process has run past its wall-clock cap. The outer `while` loop
                // relaunches and resumes seamlessly from the just-saved state.
                if let Some(limit) = config.max_runtime_secs {
                    let elapsed = train_start.elapsed().as_secs();
                    if elapsed >= limit {
                        log::info!(
                            "max_runtime_secs reached ({elapsed}s ≥ {limit}s) at e {epoch}/it {total_batch_iterations} — finalizing for restart",
                        );
                        break 'outer;
                    }
                }
            }
            // end of batch
            // log_writer.flush();
            // drop(caches);
            // debug!("e: {epoch}; end of epoch");
        }
        log::info!("finished training");

        ()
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
