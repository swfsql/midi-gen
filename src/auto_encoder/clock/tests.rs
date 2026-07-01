//! Tests for the synthetic positional clock.
//!
//! The subtle piece is [`ClockCursor::positions_ticks`]: with the **look-ahead** stack
//! bit, a tick holds the previous clock value iff the *previous* tick said "more
//! coming". So every stack (a serialized multi-finger change) collapses to a single
//! clock value shared by all its ticks, and each musical step advances the clock by
//! exactly one — and this must stay consistent when a stack is split across patch
//! boundaries (the cursor carries `pos`/`prev_more`). [`clock_signals`] is pinned for
//! its mod-before-divide (no float drift over long songs).

use super::*;
use crate::auto_encoder::data::OuterConfig;
use crate::auto_encoder::note_sequence::SingleTickNotes;

/// A single tick carrying just the look-ahead stack bit (the only field the clock reads).
fn tick(config: &OuterConfig, stack_bit: bool) -> SingleTickNotes {
    let mut t = SingleTickNotes::new(config);
    t.stack_bit = stack_bit;
    t
}

/// `bits[i] == true` means "more stack ticks follow tick i". Builds that tick stream.
fn ticks(config: &OuterConfig, bits: &[bool]) -> Vec<SingleTickNotes> {
    bits.iter().map(|&b| tick(config, b)).collect()
}

#[test]
fn config_dim_is_zero_when_disabled_else_two_per_period() {
    let off = ClockConfig::new();
    assert!(!off.enabled);
    assert_eq!(0, off.dim());

    let on = ClockConfig::new().with_enabled(true).with_periods(vec![2, 3, 5]);
    assert_eq!(2 * 3, on.dim());
}

#[test]
fn normal_ticks_advance_every_step() {
    let c = OuterConfig::new();
    let mut cur = ClockCursor::default();
    // No stacks anywhere ⇒ plain piano-roll: one clock value per tick.
    let pos = cur.positions_ticks(&ticks(&c, &[false, false, false, false]));
    assert_eq!(vec![0, 1, 2, 3], pos);
}

#[test]
fn a_stack_shares_one_clock_value_with_its_settled_tick() {
    let c = OuterConfig::new();
    let mut cur = ClockCursor::default();
    // step A (normal) | step B (stack of 3: two "more coming" then settled) | step C.
    // Look-ahead bits: [false, true, true, false, false].
    let pos = cur.positions_ticks(&ticks(&c, &[false, true, true, false, false]));
    assert_eq!(vec![0, 1, 1, 1, 2], pos);
    // 3 musical steps ⇒ 3 distinct clock values; each stack tick shares its step's value.
    let mut distinct = pos.clone();
    distinct.dedup();
    assert_eq!(vec![0, 1, 2], distinct);
}

#[test]
fn stack_split_across_patches_stays_consistent() {
    let c = OuterConfig::new();
    let bits = [false, true, true, false, false];

    // Single call (reference).
    let single = ClockCursor::default().positions_ticks(&ticks(&c, &bits));

    // Split mid-stack (after the first "more coming" tick): the carried cursor must
    // reproduce the same positions, exactly like the SSM caches carry across patches.
    let mut cur = ClockCursor::default();
    let mut split = cur.positions_ticks(&ticks(&c, &bits[..2]));
    split.extend(cur.positions_ticks(&ticks(&c, &bits[2..])));

    assert_eq!(single, split);
    assert_eq!(vec![0, 1, 1, 1, 2], split);
}

#[test]
fn clock_signals_use_integer_phase_and_wrap_without_drift() {
    let device = Device::default();
    let periods = [4usize];
    let positions = [0usize, 1, 2, 3, 4];
    let out = clock_signals(&periods, &positions, &device);
    assert_eq!([1, positions.len(), 2], out.dims());

    let vals: Vec<f32> = out.into_data().iter::<f32>().collect();
    let tau = core::f32::consts::TAU;
    for (i, &t) in positions.iter().enumerate() {
        let ang = tau * (t % 4) as f32 / 4.0;
        let (sin, cos) = (vals[i * 2], vals[i * 2 + 1]);
        assert!((sin - ang.sin()).abs() < 1e-6, "sin mismatch at t={t}");
        assert!((cos - ang.cos()).abs() < 1e-6, "cos mismatch at t={t}");
    }
    // t=4 wraps to the t=0 phase exactly (mod before the float divide).
    assert!((vals[0] - vals[8]).abs() < 1e-6);
    assert!((vals[1] - vals[9]).abs() < 1e-6);
}

/// Build a `[16, 1, io]` generation input from 16 per-channel ticks.
fn channels_input(c: &OuterConfig, ticks: Vec<SingleTickNotes>) -> Tensor<3> {
    let device = Device::default();
    let rows: Vec<Tensor<1>> = ticks.iter().map(|t| t.to_tensor(&device, c)).collect();
    Tensor::stack::<2>(rows, 0).unsqueeze_dim::<3>(1) // [16, io] → [16, 1, io]
}

#[test]
fn all_channels_null_detects_the_empty_marker_tick() {
    use crate::auto_encoder::instruments::InstrumentIndex;
    use midly::num::u7;
    let c = OuterConfig::new();

    // all 16 channels rest + no-instrument ⇒ the null marker.
    let nulls: Vec<SingleTickNotes> = (0..16).map(|_| SingleTickNotes::new(&c)).collect();
    assert_eq!(vec![true], all_channels_null(channels_input(&c, nulls), 1, &c));

    // one channel sounding a note breaks the marker.
    let mut with_note: Vec<SingleTickNotes> = (0..16).map(|_| SingleTickNotes::new(&c)).collect();
    with_note[3].set_on(u7::new(60));
    assert_eq!(vec![false], all_channels_null(channels_input(&c, with_note), 1, &c));

    // an established instrument (no-instrument sentinel off) also breaks it.
    let mut with_instr: Vec<SingleTickNotes> = (0..16).map(|_| SingleTickNotes::new(&c)).collect();
    with_instr[0].set_instrument(Some(InstrumentIndex(0)));
    assert_eq!(vec![false], all_channels_null(channels_input(&c, with_instr), 1, &c));
}
