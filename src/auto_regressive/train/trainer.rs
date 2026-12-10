//! The training loop. It has two parts:
//!
//! - [`Env`] does not change: the configs, the devices and the values that the configs set.
//! - [`TrainerState`] changes: the optimizer, the counters and the writers.
//!
//! The loop passes the model **by value** (`optim.step` takes it and returns it) through
//! `run_training` → [`Env::run_epoch`] → [`Env::train_window`] → [`Env::run_checkpoint`].
//! The `caches` of each epoch and the live window cap of the curriculum are loop values next
//! to the model, not struct fields.
//!
//! One **epoch = one song**. The trainer cuts its grid into windows of `window_ticks` ticks.
//! The windows carry the caches forward, and the gradient stops at each window edge. The
//! windows **overlap by one tick**, so the input stream has no gap at the window edges (see
//! [`Env::train_window`]). A tail fill completes the last partial window to the exact shape,
//! and its targets have zero weight. Thus the end of each song also trains.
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

/// All that the loop reads and never changes.
pub(super) struct Env<'a> {
    config: &'a TrainingConfig,
    model_config: &'a IoArConfig,
    app_args: &'a AppArgs,
    /// The autodiff device (the training steps).
    train_device: Device,
    /// The plain device under `train_device` (the constants of a window, the metrics, the
    /// renders).
    plain_device: Device,
    clock_enabled: bool,
}

/// All that the loop changes, except the model and the caches (the loop passes them by
/// value).
pub(super) struct TrainerState {
    optim: ModuleOptimizer,
    rng: ChaCha8Rng,
    epoch: usize,
    initial_epoch: usize,
    total_batch_iterations: usize,
    checkpoint_timing: tokio::time::Instant,
    cleanup_timing: tokio::time::Instant,
    /// The wall-clock start of THIS process, for the restart cap `max_runtime_secs` (the
    /// mitigation of the host-RAM leak). Each process starts it again. The resume state is
    /// on disk.
    train_start: tokio::time::Instant,
    log_writer: SummaryWriter,
    loss_metric: LossMetric,
    iter_speed_metric: IterationSpeedMetric,
    metric_meta: MetricMetadata,
    /// The fixed seed song of the renders. It comes from `sample_song_file`, or else from the
    /// first streamed song. In both cases, it stays the same across checkpoints.
    sample_song: Option<ChannelsNotes>,
    songs_rx: async_channel::Receiver<PreparedSong>,
    /// `true` after the run wrote the ground-truth render `.mid` (once in each process).
    emitted_reference: bool,
}

/// The numbers of one window, read from the device in ONE sync. Each field is already plain,
/// because each output head made its own plain copy. Thus the transaction has one tensor
/// kind. An autodiff tensor in it causes a panic (see the Code rules of `CLAUDE.md`).
struct StepMetrics {
    loss: f32,
    loss_note_on: f32,
    loss_restrike: f32,
    loss_stack: f32,
    loss_instrument: f32,
    /// The combined `acting + change` term of the scheduler.
    loss_schedule: f32,
    /// `(value, count)` pairs. A `count` of 0 means that the population of this window is
    /// empty. The value is then an empty 1.0, and the trainer does not log it.
    note_on_active: (f32, f32),
    note_gate_specificity: (f32, f32),
    /// The same specificity for each lane kind: the voiced lanes and the muted lanes of this
    /// window. The two kinds are at the two ends of the weight tilt. On an onset of a voiced
    /// lane, the weight is `note_gate_pos_weight` × `active_channel_loss_weight` ×
    /// `changed_tick_loss_weight`. On a held rest of a muted lane, it is `1`. Thus the
    /// aggregate above is a mean of two different populations.
    note_gate_specificity_voiced: (f32, f32),
    note_gate_specificity_muted: (f32, f32),
    /// The expected **false note-ons for each grid tick** under a sampled decode, for the
    /// same two lane kinds. Their sum is the total. A sampled decode draws
    /// `rng.random_bool(σ(note gate))` for each finger, and a percentage hides this count.
    /// With 8 fingers × 16 lanes, a specificity of 98% gives ~2.5 for each tick, and 99.9%
    /// gives ~0.13.
    false_ons_voiced: f32,
    false_ons_muted: f32,
    note_gate_recall: (f32, f32),
    in_mask: (f32, f32),
    /// The confidence of each factor of the chained key output heads: pitch class, octave,
    /// drum key.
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
    /// The lead-in ticks that the frontier excludes (see `frontier_mask_m` of
    /// `regression_loss`). The trainer logs it, and the curriculum never reads it.
    joint_lead_in: (f32, f32),
    restrike_recall: (f32, f32),
    restrike_specificity: (f32, f32),
    stack_recall: (f32, f32),
    stack_specificity: (f32, f32),
    instrument_acc: f32,
    /// The two links of the chained instrument output heads, apart from their joint.
    instrument_group_acc: f32,
    instrument_member: (f32, f32),
    /// The scheduler of the serialized grammar. `acting_acc` scores the acting lane over all
    /// ticks. `acting_acc_moving` scores it over the ticks where a lane changes. Read the
    /// second, because `none` is the majority outcome. `change_acc` scores the named slot over
    /// the acting lane ticks.
    acting_acc: f32,
    acting_acc_moving: (f32, f32),
    change_acc: (f32, f32),
    /// `[mean g_tmp, mean g_rim_copy]`: the mean values of the two rim gates.
    rim_gate_means: Option<(f32, f32)>,
}

impl StepMetrics {
    fn read(output: &RegressionOutputIo) -> Self {
        // A `Transaction` must have one tensor kind. Each output-head copy below is plain.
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
                .expect("the transaction must return one tensor for each registered tensor")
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
        // The two `NoteGateSilence` structs, in the order of registration:
        // `(mass, rest_count, lane_ticks)` for the voiced lanes, then for the muted lanes. The
        // code reads them as pairs only to keep each `next()` in the borrow of `pair`.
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
        // The code reads these as a pair only to keep each `next()` in the borrow of `pair`.
        // The order of the transaction is acc, group_acc, then the member pair.
        let (instrument_acc, instrument_group_acc) = pair();
        let instrument_member = pair();
        let (loss_schedule, acting_acc) = pair();
        let acting_acc_moving = pair();
        let change_acc = pair();
        // The code does not use `pair` after this line. Thus the borrow of `it` ends, and the
        // code below reads the iterator directly.
        let rim_gate_means = output.rim_gate_means.as_ref().map(|_| {
            let g: Vec<f32> = it
                .next()
                .expect("the transaction must return one tensor for each registered tensor")
                .iter::<f32>()
                .collect();
            (g[0], g[1])
        });
        // Grid ticks, not lane ticks. The two populations divide the valid lane ticks of the
        // window, so their sum divided by `LANES` is the number of scored grid ticks. The ON
        // mass divided by that number is "false note-ons for each tick". A sampled decode
        // draws exactly that: one Bernoulli for each finger at each tick.
        let grid_ticks = (voiced_ticks + muted_ticks) / LANES as f32;
        let per_tick = |mass: f32| if grid_ticks >= 0.5 { mass / grid_ticks } else { 0. };
        let false_ons_voiced = per_tick(voiced_mass);
        let false_ons_muted = per_tick(muted_mass);
        // `1 − mass / rest_count`. As with each other metric, an empty population gives no
        // value (a window in which all lanes sound has no muted population).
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

    /// The **frontier**: the joint-correct rate of the stacked changed ticks times that of the
    /// isolated changed ticks. The rim copy predicts each hold for free, so only the changed
    /// populations measure the work of the model. An empty population (`count == 0`) reads as
    /// 1.0, so a window of only holds does not stop the frontier.
    fn frontier(&self) -> f32 {
        let rate = |(acc, count): (f32, f32)| if count >= 0.5 { acc } else { 1.0 };
        rate(self.joint_changed_stacked) * rate(self.joint_changed_isolated)
    }

    /// The TensorBoard **planes**: one `(chart tag, series)` group for each `add_scalars`
    /// call.
    ///
    /// `add_scalars(chart, series)` writes each series into its own directory
    /// `<logdir>/<chart>/<name>`, under the summary tag `chart`. Thus **one group = one
    /// chart** (with its series on top of each other), and two groups are two charts.
    /// TensorBoard makes a section of the dashboard for each tag prefix before the first `/`.
    ///
    /// The group rule: series share a chart only when they have the same **unit and range**.
    /// Examples of a difference: nats against percent, the chance floor, a rate that the holds
    /// make high against a rate over the changed ticks. A comparison of the series must also
    /// tell something. Examples: the recall and specificity of one output head, or the three
    /// changed-tick splits of the frontier. The trainer logs each value in `[0, 1]` as a
    /// percentage, so all planes use the same scale.
    fn scalar_planes(
        &self,
        lr: f64,
        curriculum: CurriculumStep,
    ) -> Vec<(&'static str, HashMap<String, f32>)> {
        let mut planes = vec![
            // The optimized objective. It is a weighted sum, so it has its own scale.
            ("loss/total", plane(&[("total", self.loss)])),
            // The log-likelihood of the classification output heads (several nats at chance).
            (
                "loss/nll",
                plane(&[
                    ("note_on", self.loss_note_on),
                    ("instrument", self.loss_instrument),
                    ("schedule", self.loss_schedule),
                ]),
            ),
            // The BCE of each bit (chance ≈ ln 2 ≈ 0.69 nats), an order below the NLLs.
            (
                "loss/bit",
                plane(&[("restrike", self.loss_restrike), ("stack", self.loss_stack)]),
            ),
            // THE joint rates to read. The rim copy predicts each hold for free, so only the
            // changed-tick populations measure work (ADR-0002). The curriculum reads this chart.
            (
                "joint/changed",
                counted(&[
                    ("all", self.joint_changed),
                    ("stacked", self.joint_changed_stacked),
                    ("isolated", self.joint_changed_isolated),
                    // `frontier()` excludes it: under `Random`, its entropy stays.
                    ("lead_in", self.joint_lead_in),
                ]),
            ),
            // The populations that the holds make high. They are near the ceiling by
            // construction, so they have their own chart and do not flatten the chart above.
            (
                "joint/unmasked",
                counted(&[
                    ("active", self.joint_active),
                    ("silent", self.joint_silent),
                    ("active_settled", self.joint_active_settled),
                    ("silent_settled", self.joint_silent_settled),
                ]),
            ),
            // The two sides of the note gate: the recall on the active fingers and the
            // specificity on the rest fingers. When one increases, the other decreases, so they
            // share a chart. The chart also splits the specificity by lane kind. A muted lane
            // and a voiced lane are at the two ends of the weight tilt, so their aggregate is
            // not a rate of anything.
            (
                "note_on/gate",
                counted(&[
                    ("recall", self.note_gate_recall),
                    ("specificity", self.note_gate_specificity),
                    ("spec_voiced", self.note_gate_specificity_voiced),
                    ("spec_muted", self.note_gate_specificity_muted),
                ]),
            ),
            // THE silence metric: the expected false note-ons for each GRID tick under a
            // sampled decode. It is a count, so it has its own chart, apart from the
            // percentages above. By construction, `voiced + muted = all`.
            //
            // Read this, not the specificity. 98% and 99.9% are one pixel apart on a
            // `[0, 100]` chart, but 20× apart in the notes of a free run. Each frontier metric
            // decodes by ARGMAX (`note gate ≥ 0`), but the free run SAMPLES `σ(note gate)`. Thus
            // a note gate in `(0, 0.5)` costs nothing on the joint rates, and this chart shows
            // it. `BACKLOG.md` holds the measured rates and the open tuning questions.
            (
                "note_on/false_ons",
                plane(&[
                    ("all", self.false_ons_voiced + self.false_ons_muted),
                    ("voiced", self.false_ons_voiced),
                    ("muted", self.false_ons_muted),
                ]),
            ),
            // The chained key output heads: the joint confidence on the true key and its
            // factors. At chance, `true_key` is 1/132 ≈ 0.8% on a melodic lane and 1/65 ≈ 1.5%
            // on the drum lane. A high pitch class with a low octave is "right note, wrong
            // register". The chain exists so that the model can fix that failure.
            (
                "note_on/key",
                counted(&[
                    ("true_key", self.note_on_active),
                    ("pitch_class", self.key_pc),
                    ("octave", self.key_octave),
                    ("drum_key", self.key_drum),
                ]),
            ),
            // The pitch-class softmax mass inside the settled collection. Its floor is the
            // coverage of the mask (~55–75%), a baseline very different from `true_key`.
            ("note_on/in_mask", counted(&[("mass", self.in_mask)])),
            // The sigmoid bit output heads, one chart for each. The recall finds a collapse to
            // all zeros, and the specificity is its complement.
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
            // The chained instrument output heads: the joint and its two links. `member` has a
            // count (a window of muted lanes names no member).
            ("instrument/acc", {
                let mut series = counted(&[("member", self.instrument_member)]);
                series.insert("argmax".into(), self.instrument_acc * 100.);
                series.insert("group".into(), self.instrument_group_acc * 100.);
                series
            }),
            // The scheduler of the serialized grammar. Read `moving`. `none` is the majority
            // outcome (most musical steps have no change), so `all` is near the ceiling for
            // free. A miss on `moving` is more than one wrong column. It gives the tick to the
            // wrong lane, and each other lane repeats its tick. `change` is the named slot in
            // that lane, scored over the acting lane ticks.
            ("schedule/acc", {
                let mut series = counted(&[
                    ("moving", self.acting_acc_moving),
                    ("change", self.change_acc),
                ]);
                series.insert("all".into(), self.acting_acc * 100.);
                series
            }),
            // The value that the curriculum reads: the PRODUCT of the two changed-tick rates,
            // against the frontier threshold. An empty population counts as 1.0, so the
            // `joint/changed` chart does not show this value.
            (
                "curriculum/frontier",
                plane(&[
                    ("value", self.frontier() * 100.),
                    // The series name is a frozen TensorBoard tag.
                    ("gate", curriculum.threshold * 100.),
                ]),
            ),
            // The window counts: the window cap of this epoch, and its two ceilings (the
            // config value and the length of the song).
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
        // The rim gates. Both start at the open bias of the init. A difference between them is
        // the mix that the model learned. They are means of sigmoids, so the chart shows
        // percentages, as for each other rate.
        if let Some((tmp, rim_copy)) = self.rim_gate_means {
            planes.push((
                "rim_gate/mean",
                // The series name "copy" is a frozen TensorBoard tag. It is the rim copy.
                plane(&[("temporal", tmp * 100.), ("copy", rim_copy * 100.)]),
            ));
        }
        // A chart with only empty populations in this window has no value to write.
        planes.retain(|(_, series)| !series.is_empty());
        planes
    }
}

/// The metrics of the window curriculum for one window. The trainer loop holds them, not the
/// output heads, so they go to [`StepMetrics::scalar_planes`] as an argument.
#[derive(Clone, Copy)]
struct CurriculumStep {
    /// The live window cap of the epoch, read AFTER the frontier check of this window. It is
    /// the cap that decides whether window `i + 1` runs. It starts at 1 in each epoch.
    cap: usize,
    /// `max_consecutive_windows`: the fixed ceiling of the cap in the config.
    limit: usize,
    /// The number of windows of the grid of this song. It is the other ceiling of the depth.
    /// Thus a low `cap` does not always come from the curriculum.
    song_windows: usize,
    /// `frontier_threshold`: the value that the frontier must reach to increase the cap.
    threshold: f32,
}

/// The series of one chart, with the values already in their logged units.
fn plane(pairs: &[(&str, f32)]) -> HashMap<String, f32> {
    pairs.iter().map(|(k, v)| ((*k).into(), *v)).collect()
}

/// The series of one chart as percentages. It removes each counted metric whose population
/// is empty in this window (`count == 0` reads an empty 1.0, not a real 100%).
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

        // The invariants of the configs, checked once, not in the epoch loop. The grid of a
        // song has its own length, so a batch cannot hold different songs.
        assert_eq!(
            1, config.run.batch_size,
            "the grid alignment requires batch_size == 1"
        );
        assert!(
            config.window_ticks >= 2,
            "a teacher-forced window needs at least one input tick and one target tick"
        );
        assert_eq!(
            config.io.io_dim(),
            model_config.io_dim(),
            "the io layout of the model must match the io layout of the data (`ar_launch` \
             copies it)"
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

        // Take the counters from the newest checkpoint on disk, if the run directory holds
        // one. The model and the optimizer came from that same checkpoint.
        let resume = train_harness::resume(self.app_args);
        if resume.epoch > 0 {
            log::info!(
                "resume from checkpoint e{}-it{}. The next epoch is {}.",
                resume.epoch,
                resume.total_batch_iterations,
                resume.epoch + 1
            );
        }
        // Remove an old completion sentinel at the start. Training writes it only when the run
        // completes ALL `num_epochs`. Thus the outer `while` loop can tell "start again" (stop
        // at the runtime cap, no sentinel) from "done" (the sentinel is present).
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

    /// One epoch = one song: the window loop over its grid. Returns the model and the
    /// [`EpochOutcome`] of the epoch.
    pub(super) fn run_epoch(
        &self,
        st: &mut TrainerState,
        mut model: IoAr,
        item: PreparedSong,
    ) -> (IoAr, EpochOutcome) {
        // Without a `sample_song_file`, keep the first streamed song as the fixed seed song.
        // Thus the render of each checkpoint starts from the SAME song.
        if st.sample_song.is_none() {
            st.sample_song = Some(item.song.clone());
        }

        st.epoch += 1;
        if st.epoch > self.config.run.num_epochs {
            // The run is complete. Write the sentinel, so that the outer restart loop stops and
            // does not start a completed run again.
            train_harness::write_sentinel(self.app_args);
            return (model, EpochOutcome::Completed);
        }

        let aligned = &item.aligned;
        if aligned.t_global() < 2 {
            log::info!(
                "e {}: skip the song. It is too short to train ({} ticks).",
                st.epoch,
                aligned.t_global()
            );
            return (model, EpochOutcome::Continue);
        }
        // A defensive check. If no note sounds in the curriculum prefix of a song, the epoch
        // teaches only rests. The many real rests of the corpus already teach them. A real
        // `.mid` does not do this, but the skip of a malformed file is cheap.
        if !aligned.has_any_note() {
            log::info!(
                "e {}: skip the song. No note sounds in the curriculum prefix.",
                st.epoch
            );
            return (model, EpochOutcome::Continue);
        }

        let mut caches: Vec<Mamba3Cache> = model
            .layers
            .zero_caches(self.config.run.batch_size, &self.train_device);

        // One cursor set for each epoch, thus for each song. The start latents open the FIRST
        // window of the song, and the cursor is past them for each later window. A rollout
        // does the same with one `prime` and then its `step`s. `full_len` is the grid length
        // of the song. It has no effect on `Start` latents (only `Middle` and `End` latents
        // use it). The call gives it only to satisfy the contract.
        let mut cursors = ClassCursors::new(aligned.t_global());

        let mut outcome = EpochOutcome::Continue;
        let mut max_window_index = 1;
        for i in 0.. {
            // The last window can be PARTIAL (the end of the song). The loop uses it while it
            // holds ≥ 2 real ticks (⇒ ≥ 1 real target tick). `train_window` completes it with
            // a tail fill, and the loss masks the tail fill. The windows OVERLAP BY ONE TICK:
            // the stride comes from `TrainingConfig::window_start`, and it is not `window_ticks`.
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

    /// Trains one window, in this order:
    ///
    /// 1. Cuts the grid and uploads it.
    /// 2. Runs the teacher-forced forward and the output heads, and logs the metrics.
    /// 3. Runs the backward and the optimizer update.
    /// 4. Runs the periodic checkpoint and the renders.
    ///
    /// Returns `capped = true` when `run_checkpoint` stopped the process at
    /// `max_runtime_secs`.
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
        // **The windows overlap by one tick** ([`TrainingConfig::window_start`]). The last
        // tick of this window is only a target, and the next window reads it as its first
        // input. Thus the input stream has no gap over the full song, and the target ticks
        // divide it.
        let start = self.config.window_start(i);
        let real = t.min(aligned.t_global() - start);
        // The class-latent cursor must be at the sequence start in the first window of the
        // epoch, and at no other window. Thus the start latents run exactly once for each
        // song. Each earlier window fed `t - 1` input ticks (only the last window can be
        // partial, and no window comes after it). Thus the offset after the first window has a
        // closed form: the start latents of the first window plus each tick fed after them.
        assert_eq!(
            if i == 0 {
                0
            } else {
                model.start_latents() + i * (t - 1)
            },
            cursors.stack,
            "window {i}: the class-latent cursor does not match the count of the fed windows"
        );
        // One more prediction at the start: the start latents predict the first tick of the
        // window, so the target range starts one tick earlier.
        let primed = model.primed_predictions(cursors);
        let targets = t - 1 + primed; // One target tick for each prediction.
        let real_targets = real - 1 + primed;
        let target_start = start + 1 - primed;

        // ---- The io of the window and its tail fill, in ONE upload ----
        //
        // The trainer builds each constant of the window (the io, the validity, the loss
        // weight, the clock) on the PLAIN device under `train_device`. It goes into the
        // tracked forward as a constant. Thus it adds no graph step, and the targets need no
        // `detach`.
        let host_io = aligned.window_io_filled(start, real, t, io_cfg);
        let io: Tensor<3> = Tensor::<3>::from_data(
            burn::tensor::TensorData::new(host_io, [1, t, LANES * io_cfg.io_dim()]),
            &self.plain_device,
        )
        .cast(crate::PRECISION_D_TYPE);

        // ---- The sidecars of each target tick (the target ticks are `1 - primed .. t`) ----
        // The sound flags of each target lane tick. The trainer builds the loss weight below
        // from them on the host, so they do not become a tensor.
        let active_host = aligned.window_active_filled(target_start, real_targets, targets);
        // The validity: 0.0 on the targets of the tail fill. Thus they are not in the
        // weighted means of the loss or in the frontier populations.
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
        // The weight of the lane ticks that sound (only the loss uses it, and `1.0` has no
        // effect). It can also cover the tick at which a lane RELEASES (see
        // `TrainingConfig::active_weight_covers_releases`). For the first target, the tick
        // before the release is the grid tick before the first target, outside the target
        // range. In a later window, it is the last input tick. In the first window of a song
        // (the primed window), it is the pre-song io (each lane rests ⇒ no release).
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
        // The frontier mask. Only the metrics use it, so it is on the PLAIN device. `0.0`
        // excludes a target tick from the frontier (the trainer logs it as
        // `joint/changed/lead_in`). The lead-in is the only excluded population.
        //
        // Lane `c` names its instrument first at global tick `c`. `LaneOrder::Random` draws a
        // new channel for that lane at each parse, so those targets are a new draw in each
        // epoch. The model cannot remove that entropy.
        //
        // A lane settles that tick with its stack bit still 1, so these targets go into
        // `changed_stacked`. They keep it far below `frontier_threshold`. The cap starts at 1
        // in each epoch, and each window 0 holds the full lead-in. Thus, without the mask, no
        // song reaches window 1. The loss gives them their full weight (see `regression_loss`).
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
        // The collection masks. Only the metrics use them, so they are on the PLAIN device.
        let collection_host = aligned.window_collection_filled(target_start, real_targets, targets);
        let collection: Tensor<3> = Tensor::<3>::from_data(
            burn::tensor::TensorData::new(collection_host, [1, targets, LANES * 12]),
            &self.plain_device,
        )
        .cast(crate::PRECISION_D_TYPE);
        // The clock over the FULL window (the forward cuts it to the target ticks).
        let clock: Option<Tensor<3>> = self.clock_enabled.then(|| {
            let positions = aligned.window_clock_filled(start, real, t);
            crate::song::clock::clock_signals(
                &self.model_config.clock.periods,
                &positions,
                &self.plain_device,
            )
        });

        if st.epoch == 1 {
            log::info!("run the training forward (first epoch)");
        }
        let (output, caches_) = model.forward_regression(
            io,
            clock,
            1.0, // note_loss_scale: the real data trains each output head.
            Some(valid),
            loss_weight,
            Some(collection),
            frontier,
            caches,
            cursors,
            io_cfg,
        );
        // Carry the state, not its graph. The `cache_detach` of burn-stack takes each tensor
        // down and lifts it again with the strategy of its device. Thus the next window starts
        // a new graph, and the backward of this window releases the graph behind it.
        let caches = cache_detach(caches_);
        let loss: Tensor<1> = output.loss.clone();
        assert_eq!([1], loss.dims());

        let m = StepMetrics::read(&output);
        assert!(
            m.loss.is_finite(),
            "the loss is not finite at e{} it{}",
            st.epoch,
            st.total_batch_iterations
        );

        // The window curriculum. Increase the cap only when the model predicts the CHANGED
        // ticks well (see `TrainingConfig::frontier_threshold`).
        if m.frontier() >= self.config.frontier_threshold {
            *max_window_index += 1;
        }

        if st.epoch == 1 {
            log::info!("run the backward (first epoch)");
        }
        let grads = loss.backward();
        let grads = burn::optim::GradientsParams::from_grads(grads, &model);

        // The learning rate of this training step, from the LR schedule (warmup + cosine
        // decay).
        let lr = self.config.run.lr.get_lr(st.total_batch_iterations);

        let curriculum = CurriculumStep {
            cap: *max_window_index,
            limit: self.config.max_consecutive_windows,
            // The epoch loop uses window `i` while `window_start(i) + 2 ≤ t_global` (a window
            // needs ≥ 2 real ticks to hold one real target tick).
            song_windows: self.config.song_windows(aligned.t_global()),
            threshold: self.config.frontier_threshold,
        };
        for (chart, series) in m.scalar_planes(lr, curriculum) {
            st.log_writer
                .add_scalars(chart, &series, st.total_batch_iterations);
            // The TensorBoard flush can come later.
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
            "e {}/{}, it {}/{max_window_index}, loss {:0>7.4}. Joint: act {:0>5.1}%, \
             sil {:0>5.1}%, changed {:0>5.1}% (stk {:0>5.1} iso {:0>5.1}). on* {:0>5.1}%, \
             instr {:0>5.1}%, lr {:.2e}.",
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
            st.log_writer.flush(); // Flush the TensorBoard log at intervals.
        }

        (model, caches, capped)
    }

    /// Saves the checkpoint and the periodic renders, then checks the runtime cap
    /// `max_runtime_secs`. Returns `capped = true` when the process must stop for the restart
    /// loop.
    fn run_checkpoint(&self, st: &mut TrainerState, model: IoAr) -> (IoAr, bool) {
        let epoch = st.epoch;
        log::info!("e: {epoch}. Start the checkpoint.");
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
            .expect("the first checkpoint must have the seed song of the renders");
        let valid = model.valid();

        // Each render below writes one `.mid` for each decode of the logits of the model, from
        // ONE rollout. The decodes use the batch of the model, so two renders cost one
        // sequence of `step` calls, not two.
        //
        // - `Sampled` writes the file without a suffix. It is the render to listen to. It is
        //   the distribution, and a listener hears it (a note gate at σ = 0.4 sounds in 40% of
        //   the ticks).
        // - `Greedy` writes a `-argmax` file next to it. Each frontier metric scores this
        //   decode, so this render must agree with the charts.
        //
        // The difference between the two is the calibration, and one render alone does not
        // show it.
        //
        // The order is important for reproducibility, and this order is safe. A greedy
        // decode draws no value from `rng` (`sampling::fingers::pick_class` returns before it
        // uses `rng`), and `clean_decoded_ticks` reads its batch rows in index order. Thus the
        // sampled render gets the same rng stream as it gets with no greedy decode.
        let decodes = [DecodeSource::Sampled, DecodeSource::Greedy];

        // (1) The free-run render: teacher-forced through the first grid ticks of the song.
        // Then the output of the model feeds back.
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
        // (2) The teacher-forced render: the same span, with the REAL io fed at each tick.
        // Thus a listener hears the distribution of each tick with no drift. The count is in
        // ticks of the song. The lead-in comes in addition (`build_aligned_seed_patches`), as
        // in the seed of the free-run render above. Thus the two renders align tick for tick.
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
        // (3) The ground-truth render, once in each process. Each render compares with it.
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
        log::info!("e: {epoch}. The checkpoint and the renders are in {sample_dir:?}.");
        st.checkpoint_timing = tokio::time::Instant::now();

        // The clean stop of the mitigation of the host-RAM leak. A new checkpoint is on disk.
        // Stop if this process ran longer than its wall-clock cap. The outer `while` loop
        // starts the process again, and it resumes from the checkpoint that it just saved.
        if train_harness::runtime_capped(&st.train_start, self.config.run.max_runtime_secs) {
            log::info!(
                "the process reached max_runtime_secs ({}s ≥ {}s) at e {epoch}/it \
                 {total_batch_iterations}. Stop for the restart.",
                st.train_start.elapsed().as_secs(),
                self.config.run.max_runtime_secs.unwrap(),
            );
            return (model, true);
        }
        (model, false)
    }
}

/// The blocking training driver (it runs in `block_in_place`). It builds the [`Env`], loads
/// the model and makes the [`TrainerState`]. Then it runs one [`Env::run_epoch`] for each
/// streamed song, until the run completes, the runtime cap stops it, or the channel closes.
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
    log::info!("number of parameters: {}", model.num_params());

    let mut st = env.init_state(log_dir, rng, sample_song, songs_rx);

    log::info!("start the training loop");
    loop {
        let Ok(item) =
            tokio::runtime::Handle::current().block_on(async { st.songs_rx.recv().await })
        else {
            // The reader channel closed. Stop the loop (with no completion sentinel).
            break;
        };
        let (model_, outcome) = env.run_epoch(&mut st, model, item);
        model = model_;
        match outcome {
            EpochOutcome::Continue => {}
            EpochOutcome::Completed | EpochOutcome::RuntimeCapped => break,
        }
    }
    log::info!("the training stopped");
}
