//! The tests of the synthetic positional clock.
//!
//! The difficult part is [`ClockCursor::positions_ticks`]. A tick holds the previous clock
//! value if and only if the *previous* tick had its stack bit set. Thus all the ticks of a
//! stack share one clock value, and each musical step advances the clock by exactly one. This
//! must stay the same when a window boundary splits a stack (the cursor carries `pos` and
//! `prev_more`). A test pins the modulo before the divide in [`clock_signals`], which gives no
//! float drift over long songs.

use super::*;
use crate::song::io::IoConfig;
use crate::song::note_sequence::SingleTickNotes;

/// One tick that carries only the stack bit (the only field that the clock reads).
fn tick(config: &IoConfig, stack_bit: bool) -> SingleTickNotes {
    let mut t = SingleTickNotes::new(config);
    t.stack_bit = stack_bit;
    t
}

/// Builds a tick stream. `bits[i] == true` means that more stack ticks follow tick `i`.
fn ticks(config: &IoConfig, bits: &[bool]) -> Vec<SingleTickNotes> {
    bits.iter().map(|&b| tick(config, b)).collect()
}

#[test]
fn config_dim_is_zero_when_disabled_else_two_per_period() {
    let off = ClockConfig::new();
    assert!(!off.enabled);
    assert_eq!(0, off.dim());

    let on = ClockConfig::new()
        .with_enabled(true)
        .with_periods(vec![2, 3, 5]);
    assert_eq!(2 * 3, on.dim());
}

#[test]
fn normal_ticks_advance_every_musical_step() {
    let c = IoConfig::new();
    let mut cur = ClockCursor::default();
    // With no stack, the stream is a plain piano roll: one clock value for each tick.
    let pos = cur.positions_ticks(&ticks(&c, &[false, false, false, false]));
    assert_eq!(vec![0, 1, 2, 3], pos);
}

#[test]
fn a_stack_shares_one_clock_value_with_its_settled_tick() {
    let c = IoConfig::new();
    let mut cur = ClockCursor::default();
    // Musical step A has one tick. Musical step B is a stack of 3: two ticks with the stack
    // bit set, then the settled tick. Musical step C has one tick. The stack bits are
    // [false, true, true, false, false].
    let pos = cur.positions_ticks(&ticks(&c, &[false, true, true, false, false]));
    assert_eq!(vec![0, 1, 1, 1, 2], pos);
    // 3 musical steps give 3 distinct clock values. Each stack tick shares the value of its
    // musical step.
    let mut distinct = pos.clone();
    distinct.dedup();
    assert_eq!(vec![0, 1, 2], distinct);
}

#[test]
fn stack_split_across_patches_stays_consistent() {
    let c = IoConfig::new();
    let bits = [false, true, true, false, false];

    // One call (the reference).
    let single = ClockCursor::default().positions_ticks(&ticks(&c, &bits));

    // A split in the stack, after the first tick with the stack bit set. The carried cursor
    // must give the same positions, as the SSM caches carry across windows.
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
    // t=4 wraps to the t=0 phase exactly (the modulo comes before the float divide).
    assert!((vals[0] - vals[8]).abs() < 1e-6);
    assert!((vals[1] - vals[9]).abs() < 1e-6);
}

/// Builds a `[16, 1, io]` generation input from 16 lane ticks, one for each lane.
fn channels_input(c: &IoConfig, ticks: Vec<SingleTickNotes>) -> Tensor<3> {
    let device = Device::default();
    let rows: Vec<Tensor<1>> = ticks
        .iter()
        .map(|t| t.to_tensor(&device, c, false))
        .collect();
    Tensor::stack::<2>(rows, 0).unsqueeze_dim::<3>(1) // [16, io] → [16, 1, io]
}

#[test]
fn cat_clock3_appends_the_clock_features_broadcasting_over_batch() {
    let device = Device::default();
    // x = [b=2, seq=1, feat=2]. The clock [1, seq=1, k=2] broadcasts over the batch.
    let x = Tensor::<3>::from_floats([[[1., 2.]], [[3., 4.]]], &device);
    let clock = Some(Tensor::<3>::from_floats([[[7., 8.]]], &device));
    let out = cat_clock3(x, &clock);
    assert_eq!([2, 1, 4], out.dims());
    let v: Vec<f32> = out.into_data().iter::<f32>().collect();
    // Each sequence of the batch keeps its own [x…], then the SHARED clock [7,8].
    assert_eq!(vec![1., 2., 7., 8., 3., 4., 7., 8.], v);
}

#[test]
fn cat_clock3_none_is_identity() {
    let device = Device::default();
    let x = Tensor::<3>::from_floats([[[1., 2., 3.]]], &device);
    let out = cat_clock3(x.clone(), &None);
    assert_eq!(x.dims(), out.dims());
    assert_eq!(
        x.into_data().iter::<f32>().collect::<Vec<f32>>(),
        out.into_data().iter::<f32>().collect::<Vec<f32>>(),
    );
}

#[test]
fn cat_clock2_appends_the_clock_features_broadcasting_over_batch() {
    let device = Device::default();
    // The rank-2 form for one tick: x = [b=2, feat=2]. The clock [1, k=1] broadcasts.
    let x = Tensor::<2>::from_floats([[1., 2.], [3., 4.]], &device);
    let clock = Some(Tensor::<2>::from_floats([[9.]], &device));
    let out = cat_clock2(x, &clock);
    assert_eq!([2, 3], out.dims());
    let v: Vec<f32> = out.into_data().iter::<f32>().collect();
    assert_eq!(vec![1., 2., 9., 3., 4., 9.], v);
}

#[test]
fn cat_clock2_none_is_identity() {
    let device = Device::default();
    let x = Tensor::<2>::from_floats([[1., 2.]], &device);
    let out = cat_clock2(x.clone(), &None);
    assert_eq!(x.dims(), out.dims());
    assert_eq!(
        x.into_data().iter::<f32>().collect::<Vec<f32>>(),
        out.into_data().iter::<f32>().collect::<Vec<f32>>(),
    );
}

#[test]
fn advance_skips_null_and_the_transparent_instrument_tick() {
    // The `advance` rule: an empty tick and the instrument tick right after it are
    // transparent. They share the position of the next real tick. Each real tick advances
    // the clock by one.
    let mut cur = ClockCursor::default();
    // real, empty (transparent), instrument after empty (transparent), real, real.
    assert_eq!(0, cur.advance(false)); // real → pos 0, then bumps to 1
    assert_eq!(1, cur.advance(true)); // empty → transparent, holds at 1
    assert_eq!(1, cur.advance(false)); // instrument after empty → transparent, holds at 1
    assert_eq!(1, cur.advance(false)); // real → pos 1, then bumps to 2
    assert_eq!(2, cur.advance(false)); // real → pos 2
}

#[test]
fn all_channels_null_detects_the_empty_marker_tick() {
    use crate::song::instruments::InstrumentIndex;
    use midly::num::u7;
    let c = IoConfig::new();

    // All 16 lanes rest and have no instrument: the empty marker tick.
    let nulls: Vec<SingleTickNotes> = (0..16).map(|_| SingleTickNotes::new(&c)).collect();
    assert_eq!(
        vec![true],
        all_channels_null(channels_input(&c, nulls), 1, &c)
    );

    // One lane that sounds a note breaks the marker.
    let mut with_note: Vec<SingleTickNotes> = (0..16).map(|_| SingleTickNotes::new(&c)).collect();
    with_note[3].set_on(u7::new(60));
    assert_eq!(
        vec![false],
        all_channels_null(channels_input(&c, with_note), 1, &c)
    );

    // An instrument (the no-instrument sentinel is off) also breaks it.
    let mut with_instr: Vec<SingleTickNotes> = (0..16).map(|_| SingleTickNotes::new(&c)).collect();
    with_instr[0].set_instrument(Some(InstrumentIndex(0)));
    assert_eq!(
        vec![false],
        all_channels_null(channels_input(&c, with_instr), 1, &c)
    );
}
