//! Synthetic instrument/silence phases for the AE trainer, and their probe-gating.
//!
//! The (b) set-phase, (d1) wide-silence and (d2) deep-silence phases all train
//! constant synthetic inputs (null → instrument-select → hold) rather than real
//! lanes; the (c) change-phase input builder ([`pick_changed_instrument`]) and the
//! shared LR warmup / batch-selection helpers live here too. [`PhaseGate`] +
//! [`phase_gate_decision`] implement the probe-then-skip scheduling shared by every
//! per-epoch call site.

use crate::auto_encoder::SoftVqVaeConfig;
use crate::auto_encoder::SoftVqVaeModel;
use crate::auto_encoder::auto_encoder::RegressionOutputVae;
use crate::auto_encoder::instruments::{DRUM_PROGRAMS, InstrumentIndex, NON_DRUM_PROGRAMS};
use burn::module::AutodiffModule;
use burn::optim::ModuleOptimizer;
use burn::prelude::*;
use burn_mamba::mamba3::single_ssd::cache;
use burn_mamba::prelude::*;
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;

use super::TrainingConfig;

/// Pick a random instrument *different* from `current`, in the **same family**
/// (drum→drum, non-drum→non-drum). A `None` current is treated as non-drum.
///
/// Instrument indices (see `instruments.rs`): non-drum `InstrumentIndex(0..=113)`
/// (114 of them), drum `InstrumentIndex(114..=120)` (7). Used by the (c)
/// instrument change-phase to synthesize an instrument switch the model must
/// realize through `z` rather than the carried state.
pub(super) fn pick_changed_instrument(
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
pub(super) fn select_instr_batch(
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
pub(super) fn warmup_lr(base_lr: f64, step: usize, warmup_steps: usize) -> f64 {
    if warmup_steps == 0 {
        return base_lr;
    }
    base_lr * ((step + 1) as f64 / warmup_steps as f64).min(1.0)
}

/// Per-phase skip scheduler for the synthetic instrument phases (see
/// [`TrainingConfig::phase_skip_max_epochs`]). While a phase sits at its accuracy
/// target, a cheap forward-only probe confirms health and the phase is then skipped
/// for a doubling run of epochs (`1, 2, 4, …` up to `max_skip`) before the next
/// probe; a probe below target resets it to running (probing) every epoch.
/// `max_skip == 0` disables skipping (the phase always probes/runs).
pub(super) struct PhaseGate {
    /// Epochs still to skip — with no probe and no work — before the next probe.
    pub(super) skip_remaining: usize,
    /// Length of the current skip window; doubles per consecutive healthy probe.
    window: usize,
    max_skip: usize,
}

impl PhaseGate {
    pub(super) fn new(max_skip: usize) -> Self {
        Self {
            skip_remaining: 0,
            window: 0,
            max_skip,
        }
    }

    /// At the top of a phase: consume one blind-skip if the window allows it.
    /// Returns `true` when the phase should be skipped this epoch without probing.
    pub(super) fn take_skip(&mut self) -> bool {
        if self.skip_remaining > 0 {
            self.skip_remaining -= 1;
            true
        } else {
            false
        }
    }

    /// Record a probe outcome and schedule the next skip window.
    pub(super) fn record(&mut self, healthy: bool) {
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
    pub(super) fn force_probe(&mut self) {
        self.skip_remaining = 0;
    }
}

/// Immutable context the synthetic instrument phases ([`wide_phase_step`],
/// [`probe_wide_acc`], [`run_set_phase`], [`run_wide_silence_phase`]) all need. Bundles
/// the references they share — the configs, the train / `valid` devices, and the
/// precomputed step-0 / infinite-hold clocks for each — so the phase functions take a
/// single `&PhaseCtx` instead of a long capture list. Built once near the top of
/// [`train`], after the clocks are constructed, and passed down by shared reference.
pub(super) struct PhaseCtx<'a> {
    pub(super) config: &'a TrainingConfig,
    pub(super) model_config: &'a SoftVqVaeConfig,
    /// Autodiff device (the training steps).
    pub(super) train_device: &'a Device,
    /// Inner, non-autodiff device (the forward-only health probes).
    pub(super) valid_device: &'a Device,
    /// Step-0 clock for the autodiff phases (`None` when the clock is disabled).
    pub(super) clock_step0_train: &'a Option<Tensor<2>>,
    /// All-zeros infinite-hold clock for the autodiff phases.
    pub(super) clock_zeros_train: &'a Option<Tensor<2>>,
    /// Step-0 clock for the `valid`-device probe.
    pub(super) clock_step0_valid: &'a Option<Tensor<2>>,
    /// All-zeros infinite-hold clock for the `valid`-device probe.
    pub(super) clock_zeros_valid: &'a Option<Tensor<2>>,
}

/// Fresh encoder SSM caches at `batch`, on `device`. Factored from the inline per-batch
/// builders so the main loop and the synthetic-phase functions share one constructor.
pub(super) fn build_encoder_caches(
    model_config: &SoftVqVaeConfig,
    batch: usize,
    device: &Device,
) -> Mamba3Caches {
    cache::Mamba3SingleSsdCachesConfig::new_from_block_config(
        model_config.encoder.n_layer,
        batch,
        model_config.encoder.mamba_block.clone(),
    )
    .init(device)
    .into()
}

/// Fresh decoder SSM caches at `batch`, on `device`.
pub(super) fn build_decoder_caches(
    model_config: &SoftVqVaeConfig,
    batch: usize,
    device: &Device,
) -> Mamba3Caches {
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
    let forward_slice =
        |model: &SoftVqVaeModel, start: usize, m: usize| -> (Tensor<1>, [f32; 3], [f32; 3]) {
            let instr_slice = instr_input.clone().narrow(0, start, m); // [m, io]

            // fresh null step (batch=1, under grad) → broadcast to this slice. The null
            // tick is the stream's first tick, so its teacher-forced prev is zeros.
            let enc = build_encoder_caches(ctx.model_config, 1, ctx.train_device);
            let dec = build_decoder_caches(ctx.model_config, 1, ctx.train_device);
            let (.., enc, dec) = model.step(
                null_input.clone(),
                Some(null_input.zeros_like()),
                ctx.clock_step0_train.clone(),
                enc,
                dec,
            );
            let enc = crate::utils::cache::broadcast_batch(enc, m);
            let dec = crate::utils::cache::broadcast_batch(dec, m);
            // Prev for tick 2 = the (broadcast) null tick just fed.
            let io_w = null_input.dims()[1];
            let prev_null = null_input.clone().expand([m, io_w]);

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
                Some(prev_null),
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
                // Prev for the finite hold = the instrument tick itself (tick 2 = tick 3).
                let (out3, _enc, _dec) = model.step_regression(
                    instr_slice.clone(),
                    Some(instr_slice.clone()),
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
            // **specificity** (`NoteOnHead::rest_acc`) — silence reconstruction quality, all these
            // probes care about; col 2 stays instrument acc.
            // A Transaction must be homogeneous (the Dispatch transaction dispatches on the first
            // tensor and unwraps the rest as that kind); these are all gradient-free metric fields
            // and must be off the autodiff backend — audited in debug.
            crate::utils::debug_assert_inner(&out2.note_on.rest_acc);
            let [a2_on, a2_rest, a2_instr, a3_on, a3_rest, a3_instr]: [burn::tensor::TensorData;
                6] = burn::tensor::Transaction::default()
                .register(out2.note_on.rest_acc.clone())
                .register(out2.note_on.rest_acc.clone())
                .register(out2.instrument.acc.clone())
                .register(out3.note_on.rest_acc.clone())
                .register(out3.note_on.rest_acc.clone())
                .register(out3.instrument.acc.clone())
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
        ((config.run.batch_size * config.outer_io.patch_dim) / 3)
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
pub(super) fn probe_wide_acc(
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
    // Prev threading mirrors `wide_phase_step` exactly: zeros → null tick → held tick.
    let (.., enc, dec) = model_v.step(
        null_input_v.clone(),
        Some(null_input_v.zeros_like()),
        ctx.clock_step0_valid.clone(),
        enc,
        dec,
    );
    let enc = crate::utils::cache::broadcast_batch(enc, m);
    let dec = crate::utils::cache::broadcast_batch(dec, m);
    let io_w = null_input_v.dims()[1];
    let prev_null = null_input_v.clone().expand([m, io_w]);

    let (out2, enc2, dec2) = model_v.step_regression(
        instr_input_v.clone(),
        Some(prev_null),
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
            Some(instr_input_v.clone()),
            ctx.clock_step0_valid.clone(),
            note_loss_scale,
            enc2,
            dec2,
            &config.outer_io,
        );
        out3
    };
    // Batch the 6 accuracy reads into one device sync. Silence/instrument-only phases →
    // both note columns track gate specificity (`NoteOnHead::rest_acc`); see `wide_phase_step`.
    crate::utils::debug_assert_inner(&out2.note_on.rest_acc); // homogeneous-inner Transaction
    let [a2_on, a2_rest, a2_instr, a3_on, a3_rest, a3_instr]: [burn::tensor::TensorData; 6] =
        burn::tensor::Transaction::default()
            .register(out2.note_on.rest_acc.clone())
            .register(out2.note_on.rest_acc)
            .register(out2.instrument.acc)
            .register(out3.note_on.rest_acc.clone())
            .register(out3.note_on.rest_acc)
            .register(out3.instrument.acc)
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
pub(super) fn run_set_phase(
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
                config.run.learning_rate,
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
            let (model_, f32_loss, accs) = wide_phase_step(
                model,
                optim,
                null_input,
                &iter_instr,
                0.,
                false,
                set_lr,
                ctx,
            );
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
pub(super) fn run_wide_silence_phase(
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
                    config.run.learning_rate,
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
/// silence gate specificity (`NoteOnHead::rest_acc` — correctly rest) and the instrument
/// accuracy (`InstrumentHead::acc` — correctly no-instrument), the two things a forever-
/// silent no-instrument lane must get right. Both metrics are already on the inner
/// backend (`regression_loss` strips them); registers them in one homogeneous sync.
fn deep_silence_acc(output: &RegressionOutputVae) -> f32 {
    crate::utils::debug_assert_inner(&output.note_on.rest_acc); // homogeneous-inner Transaction
    let [d_rest, d_instr]: [burn::tensor::TensorData; 2] = burn::tensor::Transaction::default()
        .register(output.note_on.rest_acc.clone())
        .register(output.instrument.acc.clone())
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
pub(super) fn run_deep_silence_phase(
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
        None, // prev boundary: synthetic stream start ⇒ zeros
        clock,
        1.0,  // note_loss_scale: train the silent notes (like wide-silence)
        1,    // n_valid (batch = 1)
        None, // synthetic full patch: no tail padding
        None, // no collection masks (synthetic — the readout is the lane loop's)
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
        config.run.learning_rate,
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
pub(super) fn probe_deep_silence_acc(
    model: &SoftVqVaeModel,
    null_row_v: &Tensor<2>,
    ctx: &PhaseCtx,
) -> f32 {
    let config = ctx.config;
    let model_v = model.valid();
    let (input, clock) = deep_silence_input_and_clock(null_row_v, ctx.valid_device, ctx);
    let enc = build_encoder_caches(ctx.model_config, 1, ctx.valid_device);
    let dec = build_decoder_caches(ctx.model_config, 1, ctx.valid_device);
    let (output, ..) = model_v.forward_regression_prefix(
        input,
        None, // prev boundary: synthetic stream start ⇒ zeros
        clock,
        1.0,
        1,
        None, // synthetic full patch: no tail padding
        None, // no collection masks (synthetic — the readout is the lane loop's)
        enc,
        dec,
        &config.outer_io,
    );
    deep_silence_acc(&output)
}

/// Shared probe-gate decision for the per-epoch synthetic phases — returns whether the
/// phase should RUN this epoch. One call site per phase (set ×3, wide-silence,
/// deep-silence), each of which previously inlined this exact logic:
///
/// - skipping disabled (`phase_skip_max_epochs == 0`) → always run (no probe, gate
///   untouched);
/// - `phase_perturbed` (an earlier phase ran this epoch and moved the shared weights)
///   → force the gate to probe instead of blind-skipping;
/// - a pending blind-skip window → skip without probing (logged);
/// - otherwise run `probe`: `None` (no probe inputs — e.g. the set-phase without
///   `set_phase_inputs`) → run; `Some(acc)` at/above `target` → record healthy and
///   skip (logged, with the gate's next window); below → record unhealthy and run.
///
/// The probe closure is responsible for its own side effects (e.g. advancing the
/// shared instrument-rotation cursor via `select_instr_batch`), exactly as the inline
/// blocks were.
pub(super) fn phase_gate_decision(
    gate: &mut PhaseGate,
    skip_disabled: bool,
    phase_perturbed: bool,
    epoch: usize,
    name: &str,
    target: f32,
    probe: impl FnOnce() -> Option<f32>,
) -> bool {
    if skip_disabled {
        return true;
    }
    if phase_perturbed {
        gate.force_probe();
    }
    if gate.take_skip() {
        log::info!(
            "e {epoch}: {name}: skipped (healthy; {} more before re-probe)",
            gate.skip_remaining,
        );
        return false;
    }
    let Some(acc) = probe() else {
        return true;
    };
    if acc >= target {
        gate.record(true);
        log::info!(
            "e {epoch}: {name}: probe {:0>6.2}% ≥ target → skipped (next {} epoch(s))",
            acc * 100.,
            gate.skip_remaining,
        );
        false
    } else {
        gate.record(false);
        true
    }
}
