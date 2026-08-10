//! The synthetic **instrument set-phase** and its probe-gated scheduling.
//!
//! One streamed song exercises a handful of the 122 instrument classes; the readout rows for
//! every other class get no gradient for as long as that song holds the epoch. Left alone the
//! rare instruments rot. The set-phase is the fix, inherited from the auto-encoder era and
//! adapted to the io autoregressor's shape.
//!
//! **One synthetic batch element is a song opening**: every one of the 16 lanes sets a
//! distinct instrument on its first tick, then holds it. Since a single element covers 16
//! classes at once, `ceil(122 / 16) = 8` elements cover the whole alphabet in one iteration,
//! and a rotating cursor walks the classes across iterations. Lane 9 draws from the drum
//! programs and the rest from the non-drum ones, matching the corpus convention the cleaner
//! enforces at generation.
//!
//! ```text
//! element b:   [ lane0 = instr(i₀) | lane1 = instr(i₁) | … | lane9 = drum(j) | … ]
//! ticks:         select                hold                 hold  …
//! ```
//!
//! **What is supervised.** The hold transitions — "the instrument I set is still set" — are a
//! genuine prediction, and they are what keeps the readout alive. The null→instrument
//! *select* transition is not: which instrument a song opens with is a free choice, so
//! training it against a uniformly drawn synthetic class would teach a uniform prior the
//! corpus does not have. It is therefore excluded by default (`set_phase_train_select`); with
//! it on, a leading null tick is prepended and everything is supervised.
//!
//! Only the instrument head is trained here (`note_loss_scale = 0`): the synthetic ticks are
//! silent, so the note heads have nothing to say about them.

use super::TrainingConfig;
use super::trainer::{Env, TrainerState};
use crate::auto_regressive::model::{IoAr, LANES};
use crate::song::instruments::{DRUM_PROGRAMS, InstrumentIndex, NON_DRUM_PROGRAMS};
use crate::song::io::IoConfig;
use crate::song::note_sequence::SingleTickNotes;
use burn::module::AutodiffModule;
use burn::prelude::*;
use burn_mamba::mamba3::single_ssd::cache;
use burn_mamba::prelude::*;

/// The drum lane, by MIDI convention. Its instrument is drawn from the drum programs.
const DRUM_LANE: usize = 9;

/// Linear LR warmup: ramps up to `base_lr` over the first `warmup_steps` of the phase's
/// **own** (persistent) step counter, then holds. `0` means no warmup. Keeps the synthetic
/// phase from taking a divergent first step out of a cold model.
pub(crate) fn warmup_lr(base_lr: f64, step: usize, warmup_steps: usize) -> f64 {
    if warmup_steps == 0 {
        return base_lr;
    }
    base_lr * ((step + 1) as f64 / warmup_steps as f64).min(1.0)
}

/// Per-phase skip scheduler. While the phase sits at its accuracy target, a cheap
/// forward-only probe confirms health and the phase is then skipped for a doubling run of
/// epochs (`1, 2, 4, …` up to `max_skip`) before the next probe; a probe below target resets
/// it to running every epoch. `max_skip == 0` disables skipping.
pub(crate) struct PhaseGate {
    /// Epochs still to skip — with no probe and no work — before the next probe.
    skip_remaining: usize,
    /// Length of the current skip window; doubles per consecutive healthy probe.
    window: usize,
    max_skip: usize,
}

impl PhaseGate {
    pub(crate) fn new(max_skip: usize) -> Self {
        Self {
            skip_remaining: 0,
            window: 0,
            max_skip,
        }
    }

    /// At the top of a phase: consume one blind-skip if the window allows it. Returns `true`
    /// when the phase should be skipped this epoch without probing.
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
}

/// The instrument class each `(element, lane)` slot sets, walked by a rotating cursor so
/// successive iterations cover the whole alphabet.
///
/// Classes are the io's instrument bins: `0` = no-instrument, `1..=114` the non-drum
/// programs, `115..=121` the drums (see `song::instruments`). Lane 9 draws from the drums,
/// every other lane from `0..=114`.
fn instrument_slots(batch: usize, cursor: usize) -> Vec<[usize; LANES]> {
    let non_drum = 1 + NON_DRUM_PROGRAMS.len(); // class 0 + the melodic programs
    let drum = DRUM_PROGRAMS.len();
    (0..batch)
        .map(|b| {
            let mut rank = 0usize;
            core::array::from_fn(|l| {
                if l == DRUM_LANE {
                    non_drum + (cursor + b) % drum
                } else {
                    let c = (cursor + b * (LANES - 1) + rank) % non_drum;
                    rank += 1;
                    c
                }
            })
        })
        .collect()
}

/// Build one synthetic batch: `[batch, ticks, 16 · io_dim]`, where every element opens by
/// setting its 16 instruments and then holds them.
///
/// `ticks = hold + 1`, plus a leading all-null tick when the select transition is supervised
/// (see the module docs). Returns the window and its positional clock — every synthetic tick
/// is its own musical step (no stack bits are set), so the clock simply advances `0, 1, 2, …`,
/// exactly as it does over a real song's opening.
fn build_openings(
    io: &IoConfig,
    config: &TrainingConfig,
    clock: &crate::song::clock::ClockConfig,
    cursor: &mut usize,
    device: &Device,
) -> (Tensor<3>, Option<Tensor<3>>) {
    let batch = config.set_phase_batch.max(1);
    let hold = config.set_phase_hold_ticks.max(1);
    let lead = usize::from(config.set_phase_train_select);
    let ticks = lead + 1 + hold;
    let io_dim = io.io_dim();
    let slots = instrument_slots(batch, *cursor);
    *cursor += batch * (LANES - 1);

    let null = SingleTickNotes::new(io);
    let mut host = vec![0.0f32; batch * ticks * LANES * io_dim];
    for (b, element) in slots.iter().enumerate() {
        // the instrument-set tick, one distinct class per lane (no notes — the opening of a
        // real song is exactly this: the instrument establishment is the first change).
        let set: Vec<SingleTickNotes> = element
            .iter()
            .map(|&class| {
                let mut tick = SingleTickNotes::new(io);
                if class > 0 {
                    tick.set_instrument(Some(InstrumentIndex(class - 1)));
                }
                tick
            })
            .collect();
        for t in 0..ticks {
            for (l, lane_set) in set.iter().enumerate() {
                let at = ((b * ticks + t) * LANES + l) * io_dim;
                let tick = if t < lead { &null } else { lane_set };
                tick.write_io_row(&mut host[at..at + io_dim], io);
            }
        }
    }
    let window = Tensor::<3>::from_data(
        burn::tensor::TensorData::new(host, [batch, ticks, LANES * io_dim]),
        device,
    )
    .cast(crate::PRECISION_D_TYPE);
    // `[1, ticks, 2K]` — `cat_clock3` expands it over the batch.
    let clock = clock.enabled.then(|| {
        let positions: Vec<usize> = (0..ticks).collect();
        crate::song::clock::clock_signals(&clock.periods, &positions, device)
    });
    (window, clock)
}

/// Fresh SSM caches at `batch`, on `device`.
fn build_caches(env: &Env, batch: usize, device: &Device) -> Mamba3Caches {
    cache::Mamba3SingleSsdCachesConfig::new_from_block_config(
        env.model_config().n_layer,
        batch,
        env.model_config().mamba_block.clone(),
    )
    .init(device)
    .into()
}

/// Forward-only **health probe** on the non-autodiff backend (`model.valid()`) — no autograd
/// graph, no optimizer step. Returns the instrument accuracy over the synthetic openings.
fn probe(model: &IoAr, env: &Env, cursor: &mut usize) -> f32 {
    let config = env.config();
    let device = env.inference_device();
    let (window, clock) = build_openings(
        &config.io,
        config,
        &env.model_config().clock,
        cursor,
        device,
    );
    let batch = window.dims()[0];
    let model_v = model.valid();
    let (output, _caches) = model_v.forward_regression(
        window,
        clock,
        0.0, // instrument only
        None,
        None,
        None,
        build_caches(env, batch, device),
        &config.io,
    );
    output.instrument.acc.into_scalar::<f32>()
}

/// The synthetic instrument set-phase — run before each epoch's real windows.
///
/// Converges to `set_phase_acc_target` (or the `set_phase_max_iters` cap), then returns. When
/// the phase is already healthy the [`PhaseGate`] skips it for a doubling run of epochs, so
/// a converged instrument head costs one cheap probe every few epochs instead of a step per
/// epoch. A no-op when `set_phase` is off.
pub(super) fn run_set_phase(mut model: IoAr, st: &mut TrainerState, env: &Env) -> IoAr {
    let config = env.config();
    if !config.set_phase || config.set_phase_max_iters == 0 {
        return model;
    }
    let epoch = st.epoch();
    let target = config.set_phase_acc_target;

    // probe/skip scheduling (the probe advances the rotation cursor like a real iteration).
    if config.phase_skip_max_epochs > 0 {
        if st.set_gate().take_skip() {
            return model;
        }
        let acc = {
            let mut cursor = *st.instr_cursor();
            let acc = probe(&model, env, &mut cursor);
            *st.instr_cursor() = cursor;
            acc
        };
        if acc >= target {
            st.set_gate().record(true);
            log::info!(
                "e {epoch}: set-phase: probe {:0>6.2}% ≥ target → skipped",
                acc * 100.
            );
            return model;
        }
        st.set_gate().record(false);
    }

    let device = env.train_device().clone();
    let mut last_acc = 0.0f32;
    let mut iters_done = 0usize;
    for it in 0..config.set_phase_max_iters {
        iters_done = it + 1;
        let (window, clock) = {
            let mut cursor = *st.instr_cursor();
            let w = build_openings(
                &config.io,
                config,
                &env.model_config().clock,
                &mut cursor,
                &device,
            );
            *st.instr_cursor() = cursor;
            w
        };
        let batch = window.dims()[0];
        let (output, _caches) = model.forward_regression(
            window,
            clock,
            0.0, // note_loss_scale: the synthetic ticks are silent, train the instrument only
            None,
            None,
            None,
            build_caches(env, batch, &device),
            &config.io,
        );
        let loss = output.loss.clone();
        last_acc = output.instrument.acc.into_scalar::<f32>();
        let f32_loss = output.loss.inner().into_scalar::<f32>();
        assert!(
            f32_loss.is_finite(),
            "set-phase: non-finite loss at iteration {it}"
        );

        // the phase has its own persistent step counter, so the warmup is paid once across
        // every invocation rather than restarting each epoch.
        let lr = warmup_lr(
            config.run.learning_rate,
            *st.set_phase_step(),
            config.set_phase_warmup_steps,
        );
        let grads = loss.backward();
        let grads = burn::optim::GradientsParams::from_grads(grads, &model);
        model = st.optim().step(lr, model, grads);
        *st.set_phase_step() += 1;

        if it % 10 == 0 && (it > 0 || epoch == 1 || last_acc < target) {
            log::info!(
                "  set-phase it {it}: loss {f32_loss:0>7.4}; instr acc {:0>5.1}%",
                last_acc * 100.,
            );
        }
        if last_acc >= target {
            break;
        }
    }
    log::info!(
        "e {epoch}: set-phase: {iters_done} iters → instr acc {:0>6.2}%",
        last_acc * 100.,
    );
    model
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_instrument_class_is_covered_by_one_batch_rotation() {
        // 8 elements × 16 lanes = 128 slots ≥ 122 classes, split by the drum convention:
        // lane 9 draws drums, the other 15 lanes draw class 0 + the 114 melodic programs.
        let batch = 8;
        let mut seen_non_drum = std::collections::BTreeSet::new();
        let mut seen_drum = std::collections::BTreeSet::new();
        let non_drum = 1 + NON_DRUM_PROGRAMS.len();
        for element in instrument_slots(batch, 0) {
            for (l, &class) in element.iter().enumerate() {
                if l == DRUM_LANE {
                    assert!(class >= non_drum, "lane 9 must draw a drum program");
                    seen_drum.insert(class);
                } else {
                    assert!(class < non_drum, "melodic lanes must not draw drums");
                    seen_non_drum.insert(class);
                }
            }
        }
        assert_eq!(DRUM_PROGRAMS.len(), seen_drum.len());
        // 8 × 15 = 120 melodic slots over 115 classes ⇒ every one is hit.
        assert_eq!(non_drum, seen_non_drum.len());
    }

    #[test]
    fn the_rotation_moves_on_between_iterations() {
        let first = instrument_slots(2, 0);
        let second = instrument_slots(2, 2 * (LANES - 1));
        assert_ne!(
            first[0], second[0],
            "the cursor must advance the assignment"
        );
    }

    #[test]
    fn warmup_ramps_then_holds() {
        assert_eq!(1.0, warmup_lr(1.0, 0, 0)); // disabled
        assert_eq!(0.25, warmup_lr(1.0, 0, 4));
        assert_eq!(1.0, warmup_lr(1.0, 3, 4));
        assert_eq!(1.0, warmup_lr(1.0, 99, 4)); // held past the ramp
    }

    #[test]
    fn a_healthy_gate_skips_for_a_doubling_window() {
        let mut gate = PhaseGate::new(4);
        assert!(!gate.take_skip()); // nothing scheduled yet
        gate.record(true);
        assert!(gate.take_skip()); // window 1
        assert!(!gate.take_skip());
        gate.record(true);
        assert!(gate.take_skip()); // window 2
        assert!(gate.take_skip());
        assert!(!gate.take_skip());
        gate.record(false); // a failing probe resets to running every epoch
        assert!(!gate.take_skip());
    }
}
