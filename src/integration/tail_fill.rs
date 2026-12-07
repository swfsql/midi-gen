//! **The tail fill of a song**: the last window of a song is almost never a whole
//! `window_ticks`. To drop it would discard the ENDING of each song (its final cadence and
//! note-offs) at each visit. So a tail fill completes the window to the exact shape. The tail
//! fill repeats the last real tick, the same freeze that the aligned grid uses, so the JIT
//! sees one window shape. The target ticks of the tail fill have zero weight in the loss.
//!
//! The contract under test: **the tail fill changes the shape and nothing else.** A filled
//! window with its tail fill masked must give exactly the loss of its real prefix. Else
//! phantom targets would dilute the real ticks of the tail, with no sign of it.

use super::*;
use crate::auto_regressive::model::LANES;

/// `[1, targets, 16]` validity: `1.0` on the leading `real` target ticks, `0.0` on the tail
/// fill.
fn valid_mask(targets: usize, real: usize, device: &Device) -> Tensor<3> {
    let data: Vec<f32> = (0..targets)
        .flat_map(|j| std::iter::repeat_n(if j < real { 1.0 } else { 0.0 }, LANES))
        .collect();
    Tensor::<3>::from_data(
        burn::tensor::TensorData::new(data, [1, targets, LANES]),
        device,
    )
}

#[test]
fn the_tail_fill_repeats_the_last_real_tick() {
    let io = io_tiny();
    let a = aligned(chord_plus_single_song(), &io);
    let real = a.t_global().min(3);
    let filled_len = real + 2;
    let host = a.window_io_filled(0, real, filled_len, &io);
    assert_eq!(filled_len * LANES * io.io_dim(), host.len());

    let tick_width = LANES * io.io_dim();
    let last = &host[(real - 1) * tick_width..real * tick_width];
    for t in real..filled_len {
        assert_eq!(
            last,
            &host[t * tick_width..(t + 1) * tick_width],
            "tail-fill tick {t}"
        );
    }
    // and the tail fill does not change the real prefix.
    assert_eq!(a.window_io(0, real, &io), host[..real * tick_width]);
}

#[test]
fn the_sidecars_fill_as_absent_not_as_repeats() {
    // The tail fill of `active` and of the collection masks is ZEROS. A tail-fill tick is
    // neither note-bearing nor a mask reference, so each masked metric excludes it with no
    // more help.
    let io = io_tiny();
    let a = aligned(chord_plus_single_song(), &io);
    let real = a.t_global().min(3);
    let filled_len = real + 2;

    let active = a.window_active_filled(0, real, filled_len);
    assert_eq!(filled_len * LANES, active.len());
    assert!(active[real * LANES..].iter().all(|v| *v == 0.0));

    let collection = a.window_collection_filled(0, real, filled_len);
    assert_eq!(filled_len * LANES * 12, collection.len());
    assert!(collection[real * LANES * 12..].iter().all(|v| *v == 0.0));

    // The tail fill of the clock REPEATS its last position instead. The tail fill is a hold,
    // and a hold does not advance the musical step.
    let clock = a.window_clock_filled(0, real, filled_len);
    assert_eq!(filled_len, clock.len());
    assert!(clock[real - 1..].iter().all(|p| *p == clock[real - 1]));
}

#[test]
fn a_masked_filled_window_scores_exactly_like_its_real_prefix() {
    let device = Device::default();
    let io = io_tiny();
    let a = aligned(chord_plus_single_song(), &io);
    let cfg = tiny_io_ar_config(&io);
    let model = cfg.init(&device);

    let real = a.t_global().min(4);
    assert!(real >= 2, "need at least one teacher-forced pair");
    let filled_len = real + 3;

    let window = |host: Vec<f32>, len: usize| {
        Tensor::<3>::from_data(
            burn::tensor::TensorData::new(host, [1, len, LANES * io.io_dim()]),
            &device,
        )
    };
    let run = |x: Tensor<3>, mask: Option<Tensor<3>>| {
        let len = x.dims()[1];
        let (out, _c) = model.forward_regression(
            x,
            None,
            1.0,
            mask,
            None,
            None,
            None,
            ar_caches(&model, 1, &device),
            &mut ar_cursors(len),
            &io,
        );
        let n = |t: Tensor<1>| t.into_scalar::<f32>();
        (
            out.loss.into_scalar::<f32>(),
            n(out.joint.active_count) + n(out.joint.silent_count),
        )
    };

    // Both runs start at the sequence start, so both carry the primed target that the start
    // latents add. The shift is the same on the two sides of the comparison.
    let primed = model.primed_predictions(&ar_cursors(real));
    let (loss_prefix, count_prefix) = run(window(a.window_io(0, real, &io), real), None);
    let (loss_filled, count_filled) = run(
        window(a.window_io_filled(0, real, filled_len, &io), filled_len),
        Some(valid_mask(
            filled_len - 1 + primed,
            real - 1 + primed,
            &device,
        )),
    );

    assert!(
        (loss_prefix - loss_filled).abs() < 1e-5,
        "the tail fill must not change the loss: {loss_prefix} vs {loss_filled}"
    );
    assert_eq!(
        count_prefix, count_filled,
        "the tail fill must not add a metric population"
    );
}

#[test]
fn an_unmasked_filled_window_does_move_the_loss() {
    // The negative control for the test above. With no validity mask, the phantom targets DO
    // go into the weighted means. The mask prevents exactly that.
    let device = Device::default();
    let io = io_tiny();
    let a = aligned(chord_plus_single_song(), &io);
    let cfg = tiny_io_ar_config(&io);
    let model = cfg.init(&device);

    let real = a.t_global().min(4);
    let filled_len = real + 3;
    let run = |host: Vec<f32>, len: usize| {
        let x = Tensor::<3>::from_data(
            burn::tensor::TensorData::new(host, [1, len, LANES * io.io_dim()]),
            &device,
        );
        let (out, _c) = model.forward_regression(
            x,
            None,
            1.0,
            None,
            None,
            None,
            None,
            ar_caches(&model, 1, &device),
            &mut ar_cursors(len),
            &io,
        );
        out.joint.active_count.into_scalar::<f32>() + out.joint.silent_count.into_scalar::<f32>()
    };
    let count_prefix = run(a.window_io(0, real, &io), real);
    let count_filled = run(a.window_io_filled(0, real, filled_len, &io), filled_len);
    assert!(
        count_filled > count_prefix,
        "the metrics must count an unmasked tail fill (the mask removes it)"
    );
}
