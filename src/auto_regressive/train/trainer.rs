//! The training loop: an immutable [`Env`] (configs, devices, config-constant derivations)
//! and a mutable [`TrainerState`] (optimizer, counters, writers), with the
//! model threaded **by value** (`optim.step` consumes and returns it) through
//! `run_training` → [`Env::run_epoch`] → [`Env::train_window`] → [`Env::run_checkpoint`].
//! The per-epoch SSM `caches` and the curriculum's live window cap are loop-carried values
//! threaded alongside the model, not struct fields.
//!
//! One **epoch = one song**. Its aligned grid is sliced into `window_ticks`-long windows that
//! carry the SSM caches forward (truncated BPTT) and **overlap by one tick**, so the input
//! stream stays contiguous across the boundaries (see [`Env::train_window`]); the final
//! partial window is completed to the exact shape by a tail fill whose targets have zero
//! weight, so song endings train instead of being dropped.
//!
//! **The stride is `window_ticks − 1`.** A window of `t` ticks feeds its first `t − 1` ticks
//! and targets its last `t − 1`. So the next window opens on the closing tick of the previous
//! window, and the fed stream skips no tick. The three sites that need the stride read
//! `TrainingConfig::{window_start, song_windows, window_budget}`. The tests
//! `windows_overlap_by_one_tick_so_the_fed_stream_is_contiguous` and
//! `consecutive_windows_prime_only_the_first` hold it.
//!
//! **One `ClassCursors` for each epoch.** The start latents open the first window only. Each
//! window asserts the cursor against a closed form. That assert counts the fed ticks
//! (`t − 1` for each window), so it does not see the stride.
//!
//! **The TensorBoard planes** ([`StepMetrics::scalar_planes`]). One `add_scalars` call is one
//! chart. The tag prefix before the first `/` is the section of the dashboard. Rates in
//! `[0, 1]` are logged as percentages. Read them this way:
//!
//! - A chained head reports its factors next to its joint value. `note_on/key` has
//!   `{true_key, pitch_class, octave, drum_key}`, and `instrument/acc` has
//!   `{argmax, group, member}`. A high pitch class with a low octave is the right note in the
//!   wrong register.
//! - `joint/changed` also carries `lead_in`, which the frontier does not read (ADR-0011).
//!   `curriculum/frontier` plots the frontier product against `frontier_threshold`.
//!   `curriculum/window_cap` plots the live cap against both of its ceilings.
//! - `schedule/acc` has `moving`, the acting rate over the ticks where a lane changes, and
//!   `change`, the rate of the change slot over the acting lane ticks.
//! - `note_on/false_ons` is the expected count of false note-ons for each grid tick under a
//!   sampled decode, split into `voiced` and `muted` lanes. `note_on/gate` carries the matching
//!   `spec_{voiced,muted}`. Each other metric decodes by argmax (`note gate ≥ 0`), and
//!   generation samples `σ(note gate)`. With 8 fingers and 16 lanes, a specificity of 98%
//!   gives ~2.5 false note-ons for each tick, and 99.9% gives ~0.13. On a percentage chart,
//!   the two are one pixel apart.
//! - The voiced and the muted lanes are at the two ends of the weight tilt of
//!   [`regression`](crate::auto_regressive::model::regression). So their aggregate is not a
//!   rate of anything. The muted lanes get the least supervision of the output.

use super::aligned::AlignedSong;
use super::{PreparedSong, TrainingConfig};
use crate::auto_regressive::generation::{self, GenerationConfig};
use crate::auto_regressive::model::regression::RegressionOutputIo;
use crate::auto_regressive::model::{IoAr, IoArConfig, LANES};
use crate::cli::AppArgs;
use crate::sampling::DecodeSource;
use crate::song::note_sequence::ChannelsNotes;
use crate::train_harness::{self, EpochOutcome};
use burn::optim::ModuleOptimizer;
use burn::prelude::*;
use burn::{
    data::dataloader::Progress,
    train::metric::{IterationSpeedMetric, LossInput, LossMetric, Metric, MetricMetadata, Numeric},
};
use burn_mamba::burn_stack::modules::cache_detach;
use burn_mamba::burn_stack::utils::ClassCursors;
use burn_mamba::prelude::*;
use rand_chacha::ChaCha8Rng;
use std::collections::HashMap;
use std::path::Path;
use tensorboard_rs::summary_writer::SummaryWriter;

/// Everything the loop reads but never mutates.
pub(super) struct Env<'a> {
    config: &'a TrainingConfig,
    model_config: &'a IoArConfig,
    app_args: &'a AppArgs,
    /// Autodiff device (the training steps).
    train_device: Device,
    /// The plain device under `train_device` (a window's constants, metrics, samples).
    plain_device: Device,
    clock_enabled: bool,
}

/// Everything the loop mutates (besides the by-value model/caches).
pub(super) struct TrainerState {
    optim: ModuleOptimizer,
    rng: ChaCha8Rng,
    epoch: usize,
    initial_epoch: usize,
    total_batch_iterations: usize,
    checkpoint_timing: tokio::time::Instant,
    cleanup_timing: tokio::time::Instant,
    /// Wall-clock start of THIS process, for the `max_runtime_secs` graceful-restart cap (the
    /// RAM-leak mitigation). Resets per process; resume state lives on disk.
    train_start: tokio::time::Instant,
    log_writer: SummaryWriter,
    loss_metric: LossMetric,
    iter_speed_metric: IterationSpeedMetric,
    metric_meta: MetricMetadata,
    /// The fixed sample seed song. `Some` from `sample_song_file`, else captured from the
    /// first streamed song (stable across checkpoints either way).
    sample_song: Option<ChannelsNotes>,
    songs_rx: async_channel::Receiver<PreparedSong>,
    /// Whether the ground-truth reference `.mid` has been emitted (once per run).
    emitted_reference: bool,
}

/// The per-window numbers pulled off the device in ONE sync. Every field is already plain,
/// because each output head took its own copy down. So the transaction is homogeneous. An
/// autodiff tensor in it would panic (see the Code rules of CLAUDE.md).
struct StepMetrics {
    loss: f32,
    loss_note_on: f32,
    loss_restrike: f32,
    loss_stack: f32,
    loss_instrument: f32,
    /// The scheduler's combined `acting + change` term.
    loss_schedule: f32,
    /// `(value, count)` pairs — a `count` of 0 means the population was empty this window and
    /// the value is a vacuous 1.0, so it is not logged.
    note_on_active: (f32, f32),
    note_gate_specificity: (f32, f32),
    /// The same specificity split by lane kind: rows that sound somewhere in this window vs
    /// rows silent throughout. They are trained on opposite ends of a ~320× weight tilt
    /// (`note_gate_pos_weight` × `active_channel_loss_weight` × `changed_tick_loss_weight` on
    /// an onset, against `1` on a muted lane's held rest), so the aggregate above averages
    /// two different populations.
    note_gate_specificity_voiced: (f32, f32),
    note_gate_specificity_muted: (f32, f32),
    /// Expected **spurious note-ons per grid tick** under a sampled decode, split the same
    /// way — the two sum to the total. This is what generation actually draws
    /// (`rng.random_bool(σ(note gate))` per finger), and the quantity a percentage hides: at
    /// 8 fingers × 16 lanes, 98% specificity is ~2.5/tick and 99.9% is ~0.13/tick.
    false_ons_voiced: f32,
    false_ons_muted: f32,
    note_gate_recall: (f32, f32),
    in_mask: (f32, f32),
    /// The chained key head's per-factor confidence: pitch class, octave, drum key.
    key_pc: (f32, f32),
    key_octave: (f32, f32),
    key_drum: (f32, f32),
    joint_active: (f32, f32),
    joint_silent: (f32, f32),
    joint_active_settled: (f32, f32),
    joint_silent_settled: (f32, f32),
    joint_changed: (f32, f32),
    joint_changed_stacked: (f32, f32),
    joint_changed_isolated: (f32, f32),
    /// The lead-in ticks withheld from the frontier (see `regression_loss`'s
    /// `frontier_mask_m`). Reported, never read by the curriculum.
    joint_lead_in: (f32, f32),
    restrike_recall: (f32, f32),
    restrike_specificity: (f32, f32),
    stack_recall: (f32, f32),
    stack_specificity: (f32, f32),
    instrument_acc: f32,
    /// The chained instrument head's two links, read apart from their joint.
    instrument_group_acc: f32,
    instrument_member: (f32, f32),
    /// The serialized grammar's scheduler: which lane moves (over every tick, and over the
    /// ticks that actually move — the honest one, since `none` is the majority class), and
    /// which slot it moves, over the acting lane-ticks.
    acting_acc: f32,
    acting_acc_moving: (f32, f32),
    change_acc: (f32, f32),
    /// `[mean g_tmp, mean g_rim_copy]` — the rim-gate engagement diagnostic.
    rim_gate_means: Option<(f32, f32)>,
}

impl StepMetrics {
    fn read(output: &RegressionOutputIo) -> Self {
        // A `Transaction` must be homogeneous, and every output-head copy below is already plain.
        let mut tx = burn::tensor::Transaction::default()
            .register(output.loss.clone().inner())
            .register(output.note_on.loss.clone())
            .register(output.restrike.loss.clone())
            .register(output.stack.loss.clone())
            .register(output.instrument.loss.clone())
            .register(output.note_on.active_acc.clone())
            .register(output.note_on.active_count.clone())
            .register(output.note_on.rest_acc.clone())
            .register(output.note_on.rest_count.clone())
            .register(output.note_on.silence_voiced.false_on_mass.clone())
            .register(output.note_on.silence_voiced.rest_count.clone())
            .register(output.note_on.silence_voiced.lane_ticks.clone())
            .register(output.note_on.silence_muted.false_on_mass.clone())
            .register(output.note_on.silence_muted.rest_count.clone())
            .register(output.note_on.silence_muted.lane_ticks.clone())
            .register(output.note_on.note_gate_recall.clone())
            .register(output.note_on.note_gate_recall_count.clone())
            .register(output.note_on.in_mask_mass.clone())
            .register(output.note_on.in_mask_count.clone())
            .register(output.note_on.factor_acc[0].0.clone())
            .register(output.note_on.factor_acc[0].1.clone())
            .register(output.note_on.factor_acc[1].0.clone())
            .register(output.note_on.factor_acc[1].1.clone())
            .register(output.note_on.factor_acc[2].0.clone())
            .register(output.note_on.factor_acc[2].1.clone())
            .register(output.joint.active_acc.clone())
            .register(output.joint.active_count.clone())
            .register(output.joint.silent_acc.clone())
            .register(output.joint.silent_count.clone())
            .register(output.joint.active_settled_acc.clone())
            .register(output.joint.active_settled_count.clone())
            .register(output.joint.silent_settled_acc.clone())
            .register(output.joint.silent_settled_count.clone())
            .register(output.joint.changed_acc.clone())
            .register(output.joint.changed_count.clone())
            .register(output.joint.changed_stacked_acc.clone())
            .register(output.joint.changed_stacked_count.clone())
            .register(output.joint.changed_isolated_acc.clone())
            .register(output.joint.changed_isolated_count.clone())
            .register(output.joint.lead_in_acc.clone())
            .register(output.joint.lead_in_count.clone())
            .register(output.restrike.recall.clone())
            .register(output.restrike.recall_count.clone())
            .register(output.restrike.specificity.clone())
            .register(output.restrike.specificity_count.clone())
            .register(output.stack.recall.clone())
            .register(output.stack.recall_count.clone())
            .register(output.stack.specificity.clone())
            .register(output.stack.specificity_count.clone())
            .register(output.instrument.acc.clone())
            .register(output.instrument.group_acc.clone())
            .register(output.instrument.member_acc.clone())
            .register(output.instrument.member_count.clone())
            .register(output.schedule.loss.clone())
            .register(output.schedule.acting_acc.clone())
            .register(output.schedule.acting_acc_moving.clone())
            .register(output.schedule.acting_moving_count.clone())
            .register(output.schedule.change_acc.clone())
            .register(output.schedule.change_count.clone());
        if let Some(g) = &output.rim_gate_means {
            tx = tx.register(g.clone());
        }
        let data = tx.execute();
        let mut it = data.iter();
        let mut next = || -> f32 {
            it.next()
                .expect("transaction returned too few tensors")
                .iter::<f32>()
                .next()
                .unwrap()
        };
        let loss = next();
        let loss_note_on = next();
        let loss_restrike = next();
        let loss_stack = next();
        let loss_instrument = next();
        let mut pair = || (next(), next());
        let note_on_active = pair();
        let note_gate_specificity = pair();
        // the two `NoteGateSilence` structs, in registration order:
        // `(mass, rest_count, lane_ticks)` for voiced rows then for muted ones. Read as
        // pairs purely so every `next()` stays inside `pair`'s borrow of the iterator.
        let (voiced_mass, voiced_rest) = pair();
        let (voiced_ticks, muted_mass) = pair();
        let (muted_rest, muted_ticks) = pair();
        let note_gate_recall = pair();
        let in_mask = pair();
        let key_pc = pair();
        let key_octave = pair();
        let key_drum = pair();
        let joint_active = pair();
        let joint_silent = pair();
        let joint_active_settled = pair();
        let joint_silent_settled = pair();
        let joint_changed = pair();
        let joint_changed_stacked = pair();
        let joint_changed_isolated = pair();
        let joint_lead_in = pair();
        let restrike_recall = pair();
        let restrike_specificity = pair();
        let stack_recall = pair();
        let stack_specificity = pair();
        // read as a pair purely so every `next()` stays inside `pair`'s borrow of the
        // iterator; the transaction order is acc, group_acc, then the member pair.
        let (instrument_acc, instrument_group_acc) = pair();
        let instrument_member = pair();
        let (loss_schedule, acting_acc) = pair();
        let acting_acc_moving = pair();
        let change_acc = pair();
        // `pair` is dead from here on, so their borrow of `it` ends and the tail
        // below can read the iterator directly.
        let rim_gate_means = output.rim_gate_means.as_ref().map(|_| {
            let g: Vec<f32> = it
                .next()
                .expect("transaction returned too few tensors")
                .iter::<f32>()
                .collect();
            (g[0], g[1])
        });
        // Grid ticks, not lane-ticks: the two populations partition the window's valid
        // `(lane, tick)` cells, so their sum over `LANES` is how many grid ticks were scored.
        // Dividing the ON mass by that turns it into "spurious note-ons per tick", which is
        // literally what the rollout draws — one Bernoulli per finger per tick.
        let grid_ticks = (voiced_ticks + muted_ticks) / LANES as f32;
        let per_tick = |mass: f32| if grid_ticks >= 0.5 { mass / grid_ticks } else { 0. };
        let false_ons_voiced = per_tick(voiced_mass);
        let false_ons_muted = per_tick(muted_mass);
        // `1 − mass / rest_count`, skipped on an empty population like every other metric (a
        // window whose lanes all sound has no muted population at all).
        let spec = |mass: f32, rest: f32| (if rest >= 0.5 { 1. - mass / rest } else { 1. }, rest);
        let note_gate_specificity_voiced = spec(voiced_mass, voiced_rest);
        let note_gate_specificity_muted = spec(muted_mass, muted_rest);
        Self {
            loss,
            loss_note_on,
            loss_restrike,
            loss_stack,
            loss_instrument,
            loss_schedule,
            note_on_active,
            note_gate_specificity,
            note_gate_specificity_voiced,
            note_gate_specificity_muted,
            false_ons_voiced,
            false_ons_muted,
            note_gate_recall,
            in_mask,
            key_pc,
            key_octave,
            key_drum,
            joint_active,
            joint_silent,
            joint_active_settled,
            joint_silent_settled,
            joint_changed,
            joint_changed_stacked,
            joint_changed_isolated,
            joint_lead_in,
            restrike_recall,
            restrike_specificity,
            stack_recall,
            stack_specificity,
            instrument_acc,
            instrument_group_acc,
            instrument_member,
            acting_acc,
            acting_acc_moving,
            change_acc,
            rim_gate_means,
        }
    }

    /// The **frontier**: the product of the two changed-tick joint rates. Holds
    /// are free under the rim copy, so only the changed populations measure genuine
    /// work; an empty population (`count == 0`) reads as 1.0 so a hold-only window never
    /// stalls the frontier.
    fn frontier(&self) -> f32 {
        let rate = |(acc, count): (f32, f32)| if count >= 0.5 { acc } else { 1.0 };
        rate(self.joint_changed_stacked) * rate(self.joint_changed_isolated)
    }

    /// The TensorBoard **planes**: one `(chart tag, series)` group per `add_scalars` call.
    ///
    /// `add_scalars(chart, series)` writes each series into its own `<logdir>/<chart>/<name>`
    /// directory under the summary tag `chart`, so **one group = one chart** (its series
    /// overlaid) and separate groups = separate charts; TensorBoard then sections the
    /// dashboard by the tag prefix before the first `/`.
    ///
    /// Grouping rule: series share a chart only when they share a **unit and a range** —
    /// nats vs percent, chance floor, hold-inflated vs changed-tick — and only when
    /// reading them against each other means something (an output head's recall/specificity pair,
    /// the frontier's three changed-tick splits). Everything in `[0, 1]` is logged as a
    /// percentage, so no two planes disagree on scale.
    fn scalar_planes(
        &self,
        lr: f64,
        curriculum: CurriculumStep,
    ) -> Vec<(&'static str, HashMap<String, f32>)> {
        let mut planes = vec![
            // the optimized objective: a weighted sum, so its scale is its own.
            ("loss/total", plane(&[("total", self.loss)])),
            // large-alphabet log-likelihood (chance ≈ ln 128 / ln 122 ≈ 4.8 nats).
            (
                "loss/nll",
                plane(&[
                    ("note_on", self.loss_note_on),
                    ("instrument", self.loss_instrument),
                    ("schedule", self.loss_schedule),
                ]),
            ),
            // per-bit BCE (chance ≈ ln 2 ≈ 0.69 nats) — an order below the NLLs.
            (
                "loss/bit",
                plane(&[("restrike", self.loss_restrike), ("stack", self.loss_stack)]),
            ),
            // THE honest joint rates: holds are free under the rim copy, so only
            // the changed-tick populations measure work. The curriculum reads this chart.
            (
                "joint/changed",
                counted(&[
                    ("all", self.joint_changed),
                    ("stacked", self.joint_changed_stacked),
                    ("isolated", self.joint_changed_isolated),
                    // withheld from `frontier()` — irreducible entropy under `Random`.
                    ("lead_in", self.joint_lead_in),
                ]),
            ),
            // the hold-inflated populations — near-ceiling by construction, kept off the
            // chart above so they cannot flatten it.
            (
                "joint/unmasked",
                counted(&[
                    ("active", self.joint_active),
                    ("silent", self.joint_silent),
                    ("active_settled", self.joint_active_settled),
                    ("silent_settled", self.joint_silent_settled),
                ]),
            ),
            // the note gate's two sides (recall on active fingers vs specificity on rest
            // fingers) — one trades against the other, so they belong together. The
            // specificity is additionally split by lane kind, because a lane that is silent
            // all window and one that sounds are trained on opposite ends of a ~320× weight
            // tilt and their aggregate is not a rate of anything.
            (
                "note_on/gate",
                counted(&[
                    ("recall", self.note_gate_recall),
                    ("specificity", self.note_gate_specificity),
                    ("spec_voiced", self.note_gate_specificity_voiced),
                    ("spec_muted", self.note_gate_specificity_muted),
                ]),
            ),
            // THE silence metric: expected spurious note-ons per GRID tick under a sampled
            // decode — a count, so it gets its own chart rather than joining the percentages
            // above. `voiced + muted = all` by construction.
            //
            // Watch this, not the specificity: 98% and 99.9% are one pixel apart on a
            // `[0, 100]` chart and 20× apart in what generation emits. Every frontier metric
            // decodes by ARGMAX (`note gate ≥ 0`) while the rollout SAMPLES `σ(note gate)`, so a
            // note gate parked anywhere in `(0, 0.5)` is free to the joint rates and audible here.
            // Observed rates and the open re-tuning questions live in `BACKLOG.md`.
            (
                "note_on/false_ons",
                plane(&[
                    ("all", self.false_ons_voiced + self.false_ons_muted),
                    ("voiced", self.false_ons_voiced),
                    ("muted", self.false_ons_muted),
                ]),
            ),
            // key-softmax mass on the true key: floor 1/128 ≈ 0.8%.
            // the chained key head: the joint confidence and the factors it multiplies.
            // A high pitch class against a low octave is "right note, wrong register" — the
            // failure the chaining exists to let the model fix.
            (
                "note_on/key",
                counted(&[
                    ("true_key", self.note_on_active),
                    ("pitch_class", self.key_pc),
                    ("octave", self.key_octave),
                    ("drum_key", self.key_drum),
                ]),
            ),
            // key-softmax mass inside the settled collection: floor is the mask's coverage
            // (~55–75%), a completely different baseline from the true-key mass above.
            ("note_on/in_mask", counted(&[("mass", self.in_mask)])),
            // the sigmoid bit output heads, one chart each: recall is the all-zero-collapse guard,
            // specificity its complement.
            (
                "bit/restrike",
                counted(&[
                    ("recall", self.restrike_recall),
                    ("specificity", self.restrike_specificity),
                ]),
            ),
            (
                "bit/stack",
                counted(&[
                    ("recall", self.stack_recall),
                    ("specificity", self.stack_specificity),
                ]),
            ),
            // the chained instrument head: the joint and its two links. `member` is counted
            // (a window of silent lanes names no member at all).
            ("instrument/acc", {
                let mut series = counted(&[("member", self.instrument_member)]);
                series.insert("argmax".into(), self.instrument_acc * 100.);
                series.insert("group".into(), self.instrument_group_acc * 100.);
                series
            }),
            // The scheduler of the serialized grammar. `moving` is the one to read: `none`
            // is the majority outcome (most musical steps change nothing anywhere), so `all`
            // sits near the ceiling for free. A miss on `moving` is not a wrong column — it
            // hands the tick to the wrong lane, and every other lane is copied verbatim.
            // `change` is the slot within that lane, scored over the acting lane-ticks.
            ("schedule/acc", {
                let mut series = counted(&[
                    ("moving", self.acting_acc_moving),
                    ("change", self.change_acc),
                ]);
                series.insert("all".into(), self.acting_acc * 100.);
                series
            }),
            // the curriculum's decision variable: the PRODUCT of the two changed-tick
            // rates (an empty population counts as 1.0, so this is not read off the
            // `joint/changed` chart), against the threshold it has to clear.
            (
                "curriculum/frontier",
                plane(&[
                    ("value", self.frontier() * 100.),
                    // The series name is a frozen TensorBoard tag.
                    ("gate", curriculum.threshold * 100.),
                ]),
            ),
            // window counts: how deep into the song this epoch is allowed to go, and the two
            // ceilings that can bind it (the config's, and the song's own length).
            (
                "curriculum/window_cap",
                plane(&[
                    ("cap", curriculum.cap as f32),
                    ("limit", curriculum.limit as f32),
                    ("song_windows", curriculum.song_windows as f32),
                ]),
            ),
            ("optim/lr", plane(&[("lr", lr as f32)])),
        ];
        // rim-gate engagement: both halves start at the init-open bias, and divergence is
        // learned path arbitration. Means of sigmoids, so percent like every other rate.
        if let Some((tmp, rim_copy)) = self.rim_gate_means {
            planes.push((
                "rim_gate/mean",
                // The series name "copy" is a frozen TensorBoard tag. It is the rim copy.
                plane(&[("temporal", tmp * 100.), ("copy", rim_copy * 100.)]),
            ));
        }
        // a chart whose every population was empty this window has nothing to write.
        planes.retain(|(_, series)| !series.is_empty());
        planes
    }
}

/// The window curriculum's per-window metrics. They live on the trainer's loop rather than
/// on the output heads, so they reach [`StepMetrics::scalar_planes`] as an argument.
#[derive(Clone, Copy)]
struct CurriculumStep {
    /// The live per-epoch window cap, read AFTER this window's frontier check — i.e. the cap that
    /// decides whether window `i + 1` runs. Resets to 1 each epoch.
    cap: usize,
    /// `max_consecutive_windows`: the config's hard ceiling on the cap.
    limit: usize,
    /// How many windows this song's grid offers at all — the other thing that can bind the
    /// depth, and the reason a low `cap` is not always the curriculum's doing.
    song_windows: usize,
    /// `frontier_threshold`, the value the frontier product must clear to grow the cap.
    threshold: f32,
}

/// One chart's series, values already in their logged units.
fn plane(pairs: &[(&str, f32)]) -> HashMap<String, f32> {
    pairs.iter().map(|(k, v)| ((*k).into(), *v)).collect()
}

/// One chart's series as percentages, dropping every counted metric whose population
/// was empty this window (`count == 0` reads a vacuous 1.0, not a real 100%).
fn counted(pairs: &[(&str, (f32, f32))]) -> HashMap<String, f32> {
    pairs
        .iter()
        .filter(|(_, (_, count))| *count >= 0.5)
        .map(|(k, (acc, _))| ((*k).into(), acc * 100.))
        .collect()
}

impl<'a> Env<'a> {
    pub(super) fn new(
        config: &'a TrainingConfig,
        model_config: &'a IoArConfig,
        app_args: &'a AppArgs,
        train_device: Device,
    ) -> Self {
        let mut plain_device = train_device.clone().inner();
        crate::utils::device::configure_dtype(&mut plain_device);
        plain_device.seed(config.run.seed);

        // Config-constant invariants (hoisted out of the epoch loop). One song's aligned grid
        // is its own length, so batching different songs is not supported.
        assert_eq!(
            1, config.run.batch_size,
            "the global-grid alignment requires batch_size == 1"
        );
        assert!(
            config.window_ticks >= 2,
            "a teacher-forced window needs at least one input tick and one target tick"
        );
        assert_eq!(
            config.io.io_dim(),
            model_config.io_dim(),
            "the model's io layout must match the data's (sourced in `ar_launch`)"
        );

        Self {
            config,
            model_config,
            app_args,
            train_device,
            plain_device,
            clock_enabled: model_config.clock.enabled,
        }
    }

    pub(super) fn init_state(
        &self,
        log_dir: &Path,
        rng: ChaCha8Rng,
        sample_song: Option<ChannelsNotes>,
        songs_rx: async_channel::Receiver<PreparedSong>,
    ) -> TrainerState {
        let log_writer = SummaryWriter::new(log_dir.to_string_lossy().to_string());
        let optim = self.app_args.load_or_save_optim(&self.config.optimizer);

        let metric_meta = MetricMetadata {
            progress: Progress::new(0, 1, None),
            iteration: Some(0),
            lr: Some(self.config.run.lr.get_lr(0).into()),
        };

        // Resume counters from the newest on-disk checkpoint, if the artifacts dir already
        // holds history (the canonical model/optim were loaded from that same checkpoint).
        let resume = train_harness::resume(self.app_args);
        if resume.epoch > 0 {
            log::info!(
                "resuming from checkpoint e{}-it{} (continuing at epoch {})",
                resume.epoch,
                resume.total_batch_iterations,
                resume.epoch + 1
            );
        }
        // Clear any stale completion sentinel at startup: it is written only when the run
        // finishes ALL `num_epochs`, so the outer `while` loop can tell "relaunch me" (time
        // finalize, no sentinel) from "done" (sentinel present).
        train_harness::clear_sentinel(self.app_args);

        TrainerState {
            optim,
            rng,
            epoch: resume.epoch,
            initial_epoch: resume.epoch,
            total_batch_iterations: resume.total_batch_iterations,
            checkpoint_timing: tokio::time::Instant::now(),
            cleanup_timing: tokio::time::Instant::now(),
            train_start: tokio::time::Instant::now(),
            log_writer,
            loss_metric: LossMetric::new(),
            iter_speed_metric: IterationSpeedMetric::new(),
            metric_meta,
            sample_song,
            songs_rx,
            emitted_reference: false,
        }
    }

    /// One epoch = one song: the window loop over its aligned grid. Returns the model with
    /// the epoch's [`EpochOutcome`].
    pub(super) fn run_epoch(
        &self,
        st: &mut TrainerState,
        mut model: IoAr,
        item: PreparedSong,
    ) -> (IoAr, EpochOutcome) {
        // Capture the first streamed song as the fixed sample seed when no `sample_song_file`
        // was configured, so every checkpoint's sample starts from the SAME song.
        if st.sample_song.is_none() {
            st.sample_song = Some(item.song.clone());
        }

        st.epoch += 1;
        if st.epoch > self.config.run.num_epochs {
            // Natural completion — drop the sentinel so the outer restart loop stops instead
            // of relaunching a finished run.
            train_harness::write_sentinel(self.app_args);
            return (model, EpochOutcome::Completed);
        }

        let aligned = &item.aligned;
        if aligned.t_global() < 2 {
            log::info!(
                "e {}: song too short to train ({} ticks)",
                st.epoch,
                aligned.t_global()
            );
            return (model, EpochOutcome::Continue);
        }
        // Defensive: a song whose whole curriculum prefix is silent would spend the epoch
        // teaching rests, which the set phase and the corpus's abundant real rests already
        // cover. (Shouldn't happen for a real `.mid`, but a malformed one is cheap to skip.)
        if !aligned.has_any_note() {
            log::info!(
                "e {}: song is silent across the curriculum prefix — skipped",
                st.epoch
            );
            return (model, EpochOutcome::Continue);
        }

        let mut caches: Vec<Mamba3Cache> = model
            .layers
            .zero_caches(self.config.run.batch_size, &self.train_device);

        // One cursor set per epoch = per song: the start latents open the song's FIRST window
        // and are behind the cursor for every later one, which is exactly what a rollout does
        // with one `prime` followed by `step`s. `full_len` is the song's own grid length —
        // free to state, and inert for `Start` latents (only `Middle`/`End` resolve against
        // it), so it is passed for the contract's sake rather than for an effect.
        let mut cursors = ClassCursors::new(aligned.t_global());

        let mut outcome = EpochOutcome::Continue;
        let mut max_window_index = 1;
        for i in 0.. {
            // The final window may be PARTIAL (the song's tail): it is consumed as long as it
            // holds ≥ 2 real ticks (⇒ ≥ 1 real target tick); `train_window` completes it with
            // a tail fill and masks the tail fill out of the loss. Windows OVERLAP BY ONE TICK —
            // the stride is `TrainingConfig::window_start`'s, not `window_ticks`.
            if i + 1 > max_window_index
                || self.config.window_start(i) + 2 > aligned.t_global()
                || i >= self.config.max_consecutive_windows
            {
                break;
            }
            let (model_, caches_, capped) = self.train_window(
                st,
                model,
                caches,
                aligned,
                i,
                &mut max_window_index,
                &mut cursors,
            );
            model = model_;
            caches = caches_;
            if capped {
                outcome = EpochOutcome::RuntimeCapped;
                break;
            }
        }
        drop(caches);
        (model, outcome)
    }

    /// One window: slice + upload the grid, teacher-forced forward + the output heads, metrics,
    /// backward + optimizer update, then the periodic checkpoint/sample. Returns `capped = true`
    /// when `run_checkpoint` hit the `max_runtime_secs` finalize.
    #[allow(clippy::too_many_arguments)]
    fn train_window(
        &self,
        st: &mut TrainerState,
        mut model: IoAr,
        caches: Vec<Mamba3Cache>,
        aligned: &AlignedSong,
        i: usize,
        max_window_index: &mut usize,
        cursors: &mut ClassCursors,
    ) -> (IoAr, Vec<Mamba3Cache>, bool) {
        let io_cfg = &self.config.io;
        let t = self.config.window_ticks;
        // **Windows overlap by one tick** ([`TrainingConfig::window_start`]): this window's
        // closing tick is a target only and is handed to the next window as its opening
        // input, so the fed stream is contiguous over the whole song and the target ticks
        // partition it.
        let start = self.config.window_start(i);
        let real = t.min(aligned.t_global() - start);
        // The class-latent cursor must be at the sequence start on the epoch's first window
        // and nowhere else — that is what makes the start latents fire exactly once per song.
        // Every earlier window fed `t - 1` input ticks (only the last one can be partial, and
        // nothing follows it), so the offset past the first is a closed form: the latents the
        // first window spliced plus every tick handed over since.
        assert_eq!(
            if i == 0 {
                0
            } else {
                model.start_latents() + i * (t - 1)
            },
            cursors.stack,
            "window {i}: the class-latent cursor does not match the windows fed so far"
        );
        // One extra leading prediction — the window's own opening tick, predicted from the
        // latents instead of from a tick — so the target range opens one tick earlier.
        let primed = model.primed_predictions(cursors);
        let targets = t - 1 + primed; // one target tick per prediction
        let real_targets = real - 1 + primed;
        let target_start = start + 1 - primed;

        // ---- the window's io, with its tail fill to the exact shape, as ONE host upload ----
        // Every constant of the window (the io, the validity, the loss weight, the clock) is
        // built on the PLAIN device under `train_device`: it enters the tracked forward
        // as a constant, so it costs no graph step, and the targets need no `detach`.
        let host_io = aligned.window_io_filled(start, real, t, io_cfg);
        let io: Tensor<3> = Tensor::<3>::from_data(
            burn::tensor::TensorData::new(host_io, [1, t, LANES * io_cfg.io_dim()]),
            &self.plain_device,
        )
        .cast(crate::PRECISION_D_TYPE);

        // ---- per-target-tick sidecars (the target ticks are `1 - primed .. t`) ----
        // note-bearing flags per target lane-tick; the loss weight below is built from them
        // host-side, so they never need to become a tensor of their own.
        let active_host = aligned.window_active_filled(target_start, real_targets, targets);
        // validity: 0.0 on the tail-fill targets, so they leave both the loss's
        // weighted means and the frontier populations entirely.
        let valid: Tensor<3> = {
            let data: Vec<f32> = (0..targets)
                .flat_map(|j| std::iter::repeat_n(if j < real_targets { 1.0 } else { 0.0 }, LANES))
                .collect();
            Tensor::<3>::from_data(
                burn::tensor::TensorData::new(data, [1, targets, LANES]),
                &self.plain_device,
            )
            .cast(crate::PRECISION_D_TYPE)
        };
        // active-channel weighting (loss only; `1.0` is a no-op), optionally covering the tick
        // a lane RELEASES on — see `TrainingConfig::active_weight_covers_releases`. The
        // release's predecessor is the grid tick before the first target, which sits outside
        // the target range: it is the last input tick for a later window, and the pre-song io
        // (all resting ⇒ nothing to release) on the song's first, primed one.
        let loss_weight: Option<Tensor<3>> = (self.config.active_channel_loss_weight != 1.0)
            .then(|| {
                let prev_active = match target_start {
                    0 => vec![0.0; LANES],
                    t0 => aligned.window_active(t0 - 1, 1),
                };
                let data = super::lane_tick_weights(
                    &active_host,
                    &prev_active,
                    self.config.active_channel_loss_weight,
                    self.config.active_weight_covers_releases,
                );
                Tensor::<3>::from_data(
                    burn::tensor::TensorData::new(data, [1, targets, LANES]),
                    &self.plain_device,
                )
                .cast(crate::PRECISION_D_TYPE)
            });
        // Frontier mask — metric-only, PLAIN device. `0.0` withholds a target tick from the
        // curriculum's decision variable (it is reported as `joint/changed/lead_in` instead).
        // The opening lead-in is the only withheld population: lane `c` first names its
        // instrument at global tick `c`, and `LaneOrder::Random` redraws which channel that is
        // on every parse, so those targets are a fresh draw each epoch — entropy the model
        // cannot remove. A lane settles that tick with its stack bit still set, so the reveals
        // land in `changed_stacked` and pin it far below `frontier_threshold`; since the cap resets
        // to 1 per epoch and every window 0 carries the whole lead-in, no song would ever
        // reach window 1. Loss-side they stay fully weighted — see `regression_loss`.
        let frontier: Option<Tensor<3>> = io_cfg.opening_lead_in.then(|| {
            let data: Vec<f32> = (0..targets)
                .flat_map(|j| std::iter::repeat_n(f32::from(target_start + j >= LANES), LANES))
                .collect();
            Tensor::<3>::from_data(
                burn::tensor::TensorData::new(data, [1, targets, LANES]),
                &self.plain_device,
            )
            .cast(crate::PRECISION_D_TYPE)
        });
        // collection masks — metric-only, so they ride the PLAIN device.
        let collection_host = aligned.window_collection_filled(target_start, real_targets, targets);
        let collection: Tensor<3> = Tensor::<3>::from_data(
            burn::tensor::TensorData::new(collection_host, [1, targets, LANES * 12]),
            &self.plain_device,
        )
        .cast(crate::PRECISION_D_TYPE);
        // clock over the WHOLE window (the forward narrows it to the target ticks).
        let clock: Option<Tensor<3>> = self.clock_enabled.then(|| {
            let positions = aligned.window_clock_filled(start, real, t);
            crate::song::clock::clock_signals(
                &self.model_config.clock.periods,
                &positions,
                &self.plain_device,
            )
        });

        if st.epoch == 1 {
            log::info!("forward training (first epoch)");
        }
        let (output, caches_) = model.forward_regression(
            io,
            clock,
            1.0, // note_loss_scale: the real data trains every output head
            Some(valid),
            loss_weight,
            Some(collection),
            frontier,
            caches,
            cursors,
            io_cfg,
        );
        // Carry the state, not its graph: burn-stack's cache detach takes each tensor down and
        // lifts it back with the strategy of its device, so the next window starts a new
        // lineage and this window's backward frees the graph behind it.
        let caches = cache_detach(caches_);
        let loss: Tensor<1> = output.loss.clone();
        assert_eq!([1], loss.dims());

        let m = StepMetrics::read(&output);
        assert!(
            m.loss.is_finite(),
            "non-finite loss at e{} it{}",
            st.epoch,
            st.total_batch_iterations
        );

        // Window curriculum: advance only when the model actually predicts the CHANGED
        // ticks well (see `TrainingConfig::frontier_threshold`).
        if m.frontier() >= self.config.frontier_threshold {
            *max_window_index += 1;
        }

        if st.epoch == 1 {
            log::info!("calculating backwards (first epoch)");
        }
        let grads = loss.backward();
        let grads = burn::optim::GradientsParams::from_grads(grads, &model);

        // per-training-step learning rate from the schedule (warmup + cosine decay).
        let lr = self.config.run.lr.get_lr(st.total_batch_iterations);

        let curriculum = CurriculumStep {
            cap: *max_window_index,
            limit: self.config.max_consecutive_windows,
            // the epoch loop consumes window `i` while `window_start(i) + 2 ≤ t_global` (a
            // window needs ≥ 2 real ticks to hold one real target tick).
            song_windows: self.config.song_windows(aligned.t_global()),
            threshold: self.config.frontier_threshold,
        };
        for (chart, series) in m.scalar_planes(lr, curriculum) {
            st.log_writer
                .add_scalars(chart, &series, st.total_batch_iterations);
            // note: tensorboard flush may be delayed
        }

        st.metric_meta.iteration = Some(st.total_batch_iterations + 1);
        st.metric_meta.lr = Some(lr.into());
        st.metric_meta.progress.items_processed += 1;
        // A plain copy: the metric is gradient-free work, so it adds no op to the graph.
        st.loss_metric
            .update(&LossInput::new(loss.clone().inner()), &st.metric_meta)
            .expect("the loss metric must accept the window's loss");
        st.iter_speed_metric
            .update(&(), &st.metric_meta)
            .expect("the iteration-speed metric must accept the training step");
        let pc = |(acc, count): (f32, f32)| if count >= 0.5 { acc * 100. } else { f32::NAN };
        log::info!(
            "e {}/{}; it {}/{max_window_index}; loss {:0>7.4}; joint act {:0>5.1}% sil {:0>5.1}%; \
             changed {:0>5.1}% (stk {:0>5.1} iso {:0>5.1}); on* {:0>5.1}%; instr {:0>5.1}%; lr {:.2e}",
            st.epoch,
            self.config.run.num_epochs,
            i + 1,
            train_harness::metric_current(st.loss_metric.value()),
            pc(m.joint_active),
            pc(m.joint_silent),
            pc(m.joint_changed),
            pc(m.joint_changed_stacked),
            pc(m.joint_changed_isolated),
            pc(m.note_on_active),
            m.instrument_acc * 100.,
            lr,
        );

        model = st.optim.step(lr, model, grads);

        let mut capped = false;
        if train_harness::checkpoint_due(
            st.epoch,
            st.initial_epoch,
            self.config.run.num_epochs,
            self.config.run.checkpoint_secs,
            &st.checkpoint_timing,
            i == 0,
        ) {
            let (model_, capped_) = self.run_checkpoint(st, model);
            model = model_;
            capped = capped_;
        }
        st.total_batch_iterations += 1;

        drop(loss);

        if st.cleanup_timing.elapsed() > std::time::Duration::from_secs(30) {
            st.cleanup_timing = tokio::time::Instant::now();
            st.log_writer.flush(); // ensure the tensorboard log is sometimes flushed
        }

        (model, caches, capped)
    }

    /// Checkpoint + the periodic renders, then the `max_runtime_secs` graceful-finalize check
    /// (returns `capped = true` when the process should exit for the restart loop).
    fn run_checkpoint(&self, st: &mut TrainerState, model: IoAr) -> (IoAr, bool) {
        let epoch = st.epoch;
        log::info!("e: {epoch}; starting checkpoint");
        let total_batch_iterations = st.total_batch_iterations;
        train_harness::save_checkpoint(
            self.app_args,
            epoch,
            total_batch_iterations,
            &model,
            &st.optim,
            self.config.run.checkpoint_history_limit,
        );

        let gen_config = GenerationConfig::new(
            self.model_config.clone(),
            self.config.note_sequence_config.clone(),
            self.config.io.clone(),
        )
        .with_batch_size(1)
        .with_max_ticks(self.config.sample_max_ticks)
        .with_items(1)
        .with_seed(self.config.run.seed);
        let sample_dir = self.app_args.artifacts_path.join(format!(
            "{}sample-e{epoch}-it{total_batch_iterations}",
            self.app_args.prefix()
        ));
        let seed_song = st
            .sample_song
            .clone()
            .expect("the sample seed song must be set by the first checkpoint");
        let valid = model.valid();

        // Both renders below write one `.mid` per decode of the model's own logits, from a
        // SINGLE rollout each: the decodes ride the model batch, so two renders cost one
        // sequence of `step` calls rather than two. `Sampled` keeps the historical file name
        // and is the honest render (it is the distribution, and it is what a listener hears
        // — a note gate at σ = 0.4 fires 40% of the time); `Greedy` writes a `-argmax` sibling and
        // is what every frontier metric scores, so it is the render that should agree with
        // the charts. The gap between the two is calibration, which no single render shows.
        //
        // Order matters for reproducibility and this is the safe one: a greedy collapse draws
        // from `rng` nowhere (`sampling::fingers::pick_class` returns before touching it) and
        // `clean_decoded_ticks` walks its batch rows in index order, so the sampled render
        // sees exactly the rng stream it saw before the argmax sibling existed.
        let decodes = [DecodeSource::Sampled, DecodeSource::Greedy];

        // (1) free-run sample: teacher-forced through the song's leading aligned ticks, then
        // the model's own output feeds back.
        let seed_patches = generation::build_aligned_seed_patches(
            &seed_song,
            &self.config.io,
            self.config.sample_seed_ticks,
            &self.plain_device,
        );
        generation::generate_songs(
            &valid,
            &gen_config,
            &self.plain_device,
            &seed_patches,
            &decodes,
            &sample_dir,
            &mut st.rng,
        );
        // (2) teacher-forced render: the same span with the REAL io fed at every tick, so what
        // you hear is the per-tick distribution with no drift. Song ticks — the opening
        // lead-in rides on top (`build_aligned_seed_patches`), exactly as it does in the
        // free-run sample's seed above, so the two renders stay tick-for-tick comparable.
        let render_ticks = self.config.sample_seed_ticks + self.config.sample_max_ticks;
        if self.config.sample_teacher_forced {
            generation::render::render_teacher_forced(
                &valid,
                &gen_config,
                &seed_song,
                render_ticks,
                &decodes,
                &self.plain_device,
                &sample_dir,
                &mut st.rng,
            );
        }
        // (3) the ground-truth reference, once per run — what every render is compared to.
        if !st.emitted_reference {
            generation::render::emit_quantized_song(
                &gen_config,
                &seed_song,
                render_ticks,
                &self.plain_device,
                &self.app_args.artifacts_path,
                &mut st.rng,
            );
            st.emitted_reference = true;
        }
        log::info!("e: {epoch}; checkpoint + samples saved to {sample_dir:?}");
        st.checkpoint_timing = tokio::time::Instant::now();

        // Graceful finalize for the RAM-leak mitigation: now that a fresh checkpoint is on
        // disk, exit if this process has run past its wall-clock cap. The outer `while` loop
        // relaunches and resumes seamlessly from the just-saved state.
        if train_harness::runtime_capped(&st.train_start, self.config.run.max_runtime_secs) {
            log::info!(
                "max_runtime_secs reached ({}s ≥ {}s) at e {epoch}/it {total_batch_iterations} — finalizing for restart",
                st.train_start.elapsed().as_secs(),
                self.config.run.max_runtime_secs.unwrap(),
            );
            return (model, true);
        }
        (model, false)
    }
}

/// The blocking training driver (runs inside `block_in_place`): build the [`Env`], load the
/// model, init the [`TrainerState`], then drive one [`Env::run_epoch`] per streamed song
/// until completion / runtime cap / channel end.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_training(
    config: &TrainingConfig,
    model_config: &IoArConfig,
    train_device: Device,
    app_args: &AppArgs,
    log_dir: &Path,
    rng: ChaCha8Rng,
    sample_song: Option<ChannelsNotes>,
    songs_rx: async_channel::Receiver<PreparedSong>,
) {
    let env = Env::new(config, model_config, app_args, train_device);
    let mut model: IoAr = app_args.load_or_save_model(model_config, &env.train_device);
    log::info!("Number of parameters: {}", model.num_params());

    let mut st = env.init_state(log_dir, rng, sample_song, songs_rx);

    log::info!("starting training loop");
    loop {
        let Ok(item) =
            tokio::runtime::Handle::current().block_on(async { st.songs_rx.recv().await })
        else {
            // The reader channel closed — end the loop (no completion sentinel).
            break;
        };
        let (model_, outcome) = env.run_epoch(&mut st, model, item);
        model = model_;
        match outcome {
            EpochOutcome::Continue => {}
            EpochOutcome::Completed | EpochOutcome::RuntimeCapped => break,
        }
    }
    log::info!("finished training");
}
